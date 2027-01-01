/**
 *  @file include/usearch/utilities/types.hpp
 *  @author Ash Vardanian
 *  @date July 17, 2026
 *  @brief Vector Search helper structures and types
 */
#pragma once
#if !(__cplusplus >= 202302L || (defined(_MSVC_LANG) && _MSVC_LANG > 202002L))
#error "USearch requires C++23 or later"
#endif

#include <cassert> // `assert` - the `compact_neighbors` contract
#include <cstddef> // `std::byte` - a UUID's storage
#include <cstdint> // `std::uint32_t`, `std::uint64_t` - the fixed-width aliases
#include <cstring> // `std::memmove`, `std::memcmp`, `std::memcpy` - ranks shift, UUIDs compare

#include <array>       // `std::array` - a quad's keys and admissions
#include <atomic>      // `std::atomic_ref` - under `standard_atomic_ref`
#include <bit>         // `std::bit_cast` - hashing `uuid128_t` as two words, `std::bit_width` - the bijection's span
#include <charconv>    // `std::from_chars` - a GPU's ordinal in its name
#include <compare>     // `std::strong_ordering` - a `shard_node`'s order, shard first
#include <concepts>    // `std::convertible_to` - the string-view conversion's constraint, `std::unsigned_integral`
#include <functional>  // `std::hash` - specialized for `uuid128_t` below, `std::less`
#include <limits>      // `std::numeric_limits` - where a saturating sum stops
#include <memory>      // `std::unique_ptr`, `std::allocator_traits`, `std::construct_at` - `allocate_unique`
#include <optional>    // `std::optional` - the identity a `uuid128_t` may render
#include <span>        // `std::span` - the byte views
#include <string_view> // `std::string_view` - names of dtypes
#include <type_traits> // `std::type_identity_t`, `std::conditional_t` - the kit cascades, `std::underlying_type_t`
#include <utility>     // `std::make_index_sequence` - a round's static tail, `std::to_underlying`, `std::in_range`

#include "usearch/types.h" // `usearch_status_t` - the codes mirrored here, and the `USEARCH_OS_*_` identity
#include "usearch/utilities/sanitizers.hpp" // `annotate_lock_shared_started` - the gate's TSan annotations

/*  Compiling for x86: USEARCH_ARCH_X8664_
 *  @see Intel predefined macros: https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2024-2/additional-predefined-macros.html */
#if defined(__x86_64__) || defined(_M_X64)
#define USEARCH_ARCH_X8664_ 1
#else
#define USEARCH_ARCH_X8664_ 0
#endif

/* Compiling for IBM Z: USEARCH_ARCH_S390X_ */
#if defined(__s390x__)
#define USEARCH_ARCH_S390X_ 1
#else
#define USEARCH_ARCH_S390X_ 0
#endif

/* Compiling for WASM: USEARCH_ARCH_WASM_ */
#if defined(__wasm__) || defined(__EMSCRIPTEN__)
#define USEARCH_ARCH_WASM_ 1
#else
#define USEARCH_ARCH_WASM_ 0
#endif

/** GPU backends compiled into this unit: USEARCH_ARCH_CUDA_, USEARCH_ARCH_ROCM_,
 *  USEARCH_ARCH_METAL_. CMake defines each from its `USEARCH_BUILD_*` option, since the toolchain
 *  alone cannot tell a dispatch unit that holds a vendor's variants from one that merely sees its
 *  headers. */
#if !defined(USEARCH_ARCH_CUDA_)
#define USEARCH_ARCH_CUDA_ 0
#endif
#if !defined(USEARCH_ARCH_ROCM_)
#define USEARCH_ARCH_ROCM_ 0
#endif
#if !defined(USEARCH_ARCH_METAL_)
#define USEARCH_ARCH_METAL_ 0
#endif

/*  The `alignas` width that keeps two threads' words off one cache line, picked from the target as
 *  ForkUnion picks `FORKUNION_DEFAULT_ALIGNMENT`; `ram_device.hpp` asserts the two agree. */
#if !defined(USEARCH_DEFAULT_ALIGNMENT)
#if USEARCH_ARCH_S390X_
#define USEARCH_DEFAULT_ALIGNMENT 256
#elif USEARCH_ARCH_WASM_
#define USEARCH_DEFAULT_ALIGNMENT 64
#else
#define USEARCH_DEFAULT_ALIGNMENT 128
#endif
#endif // !defined(USEARCH_DEFAULT_ALIGNMENT)

/** Pre-announced sister-library namespaces, so the project-wide shortcuts below are
 *  legal before any of their headers is included. */
namespace ashvardanian {
namespace numkong {}
namespace stringzilla {}
namespace forkunion {}
namespace smashtable {}
} // namespace ashvardanian

namespace unum::usearch {
namespace nk = ashvardanian::numkong;
namespace fu = ashvardanian::forkunion;
namespace sz = ashvardanian::stringzilla;
namespace st = ashvardanian::smashtable;
} // namespace unum::usearch

namespace unum::usearch::utilities {

/** The base Linux adds to syscall numbers on MIPS and Alpha, so mirrored numbers add it too. */
#if defined(_MIPS_SIM) && _MIPS_SIM == _ABIO32
inline constexpr long linux_syscall_offset_k = 4000;
#elif defined(_MIPS_SIM) && _MIPS_SIM == _ABI64
inline constexpr long linux_syscall_offset_k = 5000;
#elif defined(_MIPS_SIM) && _MIPS_SIM == _ABIN32
inline constexpr long linux_syscall_offset_k = 6000;
#elif defined(__alpha__)
inline constexpr long linux_syscall_offset_k = 110;
#else
inline constexpr long linux_syscall_offset_k = 0;
#endif

using f64_t = double;
using f32_t = float;

using i64_t = std::int64_t;
using i32_t = std::int32_t;
using i16_t = std::int16_t;
using i8_t = std::int8_t;

using u64_t = std::uint64_t;
using u32_t = std::uint32_t;
using u16_t = std::uint16_t;
using u8_t = std::uint8_t;

/** One word of 64 packed single-bit lanes - the storage a membership bitset walks. An
 *  alias rather than an enumeration: only one of the seven atomic references admits an
 *  enumeration's width, and a bitset binds whichever one its CPU class names. */
using u1x64_t = u64_t;

/** The half-width sibling, for matrices a device addresses in 32-bit words. */
using u1x32_t = u32_t;

/** "usearch3" read as a little-endian word - the one magic fronting every USearch
 *  payload; the word right after it discriminates the layout. */
inline constexpr u64_t usearch_magic_k = 0x3368637261657375ull;

/** The 128-bit key default - the SafeGraphs @c uuid column, one UUID per node. */
struct uuid128_t {
    std::byte bytes[16];

    bool operator==(uuid128_t const& other) const noexcept {
        return std::memcmp(bytes, other.bytes, sizeof(bytes)) == 0;
    }

    /** Byte-wise order, so ranked ties break the same way on every shard and residency. */
    std::strong_ordering operator<=>(uuid128_t const& other) const noexcept {
        return std::memcmp(bytes, other.bytes, sizeof(bytes)) <=> 0;
    }
};
static_assert(std::is_trivially_copyable_v<uuid128_t> && sizeof(uuid128_t) == 16,
              "Keys cross the C interface and index files as sixteen raw bytes");

/** The @c uuid128_t every binding renders the integer @p identity as: big-endian in the trailing
 *  eight bytes. */
constexpr uuid128_t uuid_of(u64_t identity) noexcept {
    uuid128_t key {};
    for (std::size_t byte = 0; byte != sizeof(identity); ++byte)
        key.bytes[sizeof(key.bytes) - 1 - byte] = static_cast<std::byte>(identity >> (byte * 8));
    return key;
}

/** The integer identity @ref uuid_of renders as @p key, or none when its leading eight bytes are
 *  not zero. */
constexpr std::optional<u64_t> identity_of(uuid128_t const& key) noexcept {
    u64_t identity = 0;
    for (std::size_t byte = 0; byte != sizeof(key.bytes); ++byte) {
        if (byte < sizeof(identity) && key.bytes[byte] != std::byte {0}) return std::nullopt;
        identity = identity << 8 | static_cast<u64_t>(key.bytes[byte]);
    }
    return identity;
}

/** The single-byte scalar every allocator deals in - the unit of raw storage, and the C++
 *  counterpart of @c usearch_byte_t. */
using byte_t = std::byte;
static_assert(sizeof(byte_t) == sizeof(usearch_byte_t), "One raw byte on both sides of the C interface");

/** The @p value_type_ stored @p bytes past @p address, on the host and in kernels alike. */
template <typename value_type_>
#if defined(__CUDACC__) || defined(__HIP__)
__host__ __device__
#endif
    inline value_type_* advance_bytes(void* address, std::size_t bytes) noexcept {
    byte_t* const stepped = static_cast<byte_t*>(address) + bytes;
    return reinterpret_cast<value_type_*>(stepped);
}

/** The same over memory the caller only reads, which stays read-only. */
template <typename value_type_>
#if defined(__CUDACC__) || defined(__HIP__)
__host__ __device__
#endif
    inline value_type_ const* advance_bytes(void const* address, std::size_t bytes) noexcept {
    byte_t const* const stepped = static_cast<byte_t const*>(address) + bytes;
    return reinterpret_cast<value_type_ const*>(stepped);
}

/** A mutable run of raw bytes - the staging & carve currency of writers. */
using bytes_span_t = std::span<byte_t>;

/** A read-only run of raw bytes - the currency of readers & mapped payloads. */
using bytes_view_t = std::span<byte_t const>;

/** @p value as its C caller stored it, which may lie past its enumerators and outside the C++
 *  enum's range, so reading it this way loads no out-of-range enum. */
template <typename enum_type_>
constexpr std::underlying_type_t<enum_type_> stored_enum_value(enum_type_ const& value) noexcept {
    return std::bit_cast<std::underlying_type_t<enum_type_>>(value);
}

/** Whether @p value, read as stored, lies outside @b [0,last], which a negative value does even
 *  where comparing the enums themselves would promote it to a small signed integer. */
template <typename enum_type_>
constexpr bool past_last_enumerator(enum_type_ const& value, enum_type_ last) noexcept {
    std::underlying_type_t<enum_type_> const stored = stored_enum_value(value);
    return std::cmp_less(stored, 0) || std::cmp_greater(stored, std::to_underlying(last));
}

/** The bytes behind @p count typed elements at @p data, read-only. */
template <typename value_type_>
bytes_view_t bytes_of(value_type_ const* data, std::size_t count) noexcept {
    return std::as_bytes(std::span {data, count});
}

/** The bytes behind @p count typed elements at @p data, writable. */
template <typename value_type_>
bytes_span_t bytes_of(value_type_* data, std::size_t count) noexcept {
    return std::as_writable_bytes(std::span {data, count});
}

/** The typed elements behind @p bytes, the inverse of @ref bytes_of and the one place a payload's
 *  bytes are read back as its elements; a trailing partial element is left out. */
template <typename element_type_>
std::span<element_type_ const> elements_of(bytes_view_t bytes) noexcept {
    return {reinterpret_cast<element_type_ const*>(bytes.data()), bytes.size() / sizeof(element_type_)};
}

/** The writable typed elements behind @p bytes, for a codec decoding straight into its slice. */
template <typename element_type_>
std::span<element_type_> elements_of(bytes_span_t bytes) noexcept {
    return {reinterpret_cast<element_type_*>(bytes.data()), bytes.size() / sizeof(element_type_)};
}

/** The characters behind @p bytes, as the view every string type converts from. */
inline std::string_view chars_of(bytes_view_t bytes) noexcept {
    return {reinterpret_cast<char const*>(bytes.data()), bytes.size()};
}

/** A tape in memory its creator owns: entries end to end in @c elements, entry @c i spanning
 *  @c offsets[i] up to @c offsets[i+1], so one offset more than entries closes the last. */
template <typename element_type_>
struct tape_view {
    element_type_* elements = nullptr;
    std::span<std::size_t const> offsets;

    /** Entries the tape holds. */
    std::size_t size() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }

    /** Entry @p entry. */
    std::span<element_type_> operator[](std::size_t entry) const noexcept {
        return {elements + offsets[entry], offsets[entry + 1] - offsets[entry]};
    }

    /** The @p count entries from @p first, their offsets still counting from @c elements. */
    tape_view subview(std::size_t first, std::size_t count) const noexcept {
        return {elements, offsets.subspan(first, count + 1)};
    }
};

/** The process-wide allocator, named rather than defaulted: a container takes this when
 *  no arena, memory domain or device owns its bytes, so every such placement is one grep
 *  away instead of hiding in an omitted argument. */
struct global_allocator_t {};
inline constexpr global_allocator_t global_allocator {};

template <typename value_type_, typename allocator_type_>
struct allocator_delete {
    using allocator_t = typename std::allocator_traits<allocator_type_>::template rebind_alloc<value_type_>;
    [[no_unique_address]] allocator_t allocator {};

    void operator()(value_type_* pointer) const noexcept {
        if (!pointer) return;
        auto owner = allocator;
        std::destroy_at(pointer);
        owner.deallocate(pointer, 1);
    }
};

template <typename value_type_, typename allocator_type_>
using allocated_pointer = std::unique_ptr<value_type_, allocator_delete<value_type_, allocator_type_>>;

template <typename value_type_, typename allocator_type_, typename... arguments_types_>
allocated_pointer<value_type_, allocator_type_> allocate_unique(allocator_type_ const& allocator,
                                                                arguments_types_&&... arguments) noexcept {
    static_assert(std::is_nothrow_constructible_v<value_type_, arguments_types_...>,
                  "construction follows the allocation in noexcept code, so a throw would leak the block");
    using deleter_t = allocator_delete<value_type_, allocator_type_>;
    typename deleter_t::allocator_t owner {allocator};
    auto* pointer = owner.allocate(1);
    if (pointer) std::construct_at(pointer, std::forward<arguments_types_>(arguments)...);
    return {pointer, deleter_t {owner}};
}

/** The padding that keeps two threads' words off one line; see @c USEARCH_DEFAULT_ALIGNMENT. */
inline constexpr std::size_t default_alignment_k = USEARCH_DEFAULT_ALIGNMENT;
static_assert(default_alignment_k >= 8 && (default_alignment_k & (default_alignment_k - 1)) == 0,
              "Aligned allocations and alignas take this width, which must be a power of two covering a 64-bit word");

/** The user-space virtual address width of x86-64 and Arm64 under four-level paging, which bounds
 *  how many records any one collection can ever place. */
inline constexpr std::size_t address_bits_k = 48;

/** Who scores a pair: a search ranking results, or a builder linking nodes. A score alike for both
 *  serves either; a sequence kit builds by its sketches and searches by its canonical score. */
enum class score_role_t : bool { search_k, build_k };

/** How one step of a walk - a batch of landmarks or one expansion round - left it, in every tier. */
enum class walk_step_t : u32_t {

    /** The walk goes on: landmarks entered the frontier, or a round staged candidates to drain. */
    advanced_k,

    /** Nothing left can improve the candidates: every landmark is visited, or the frontier's
     *  nearest lies past the full candidates' radius. */
    exhausted_k,

    /** Scratch or metric staging refused mid-step: drain what staged, then stop. */
    saturated_k,

    /** The walk's fold asked to stop, so the walk ends with what it holds. */
    sated_k,
};

/** A fold's answer to each batch a walk scores: keep walking, or end the walk successfully. */
enum class walk_demand_t : bool {

    /** Keep walking. */
    continue_k,

    /** End the walk now, successfully, with what the fold holds. */
    sated_k,
};

/** The default fold of every tier: reads nothing and never ends the walk, so a walk that folds
 *  nothing inlines the axis away. */
struct dummy_fold_t {
    template <typename... batch_types_>
    constexpr walk_demand_t absorb(batch_types_ const&...) const noexcept {
        return walk_demand_t::continue_k;
    }
};

/** No seeding walk: a search walks once, by its canonical score. */
struct unseeded_t {};

/** A seeding walk's query and the metric scoring it, both held for one search. */
template <typename query_type_, typename metric_type_>
struct seeding_walk {
    query_type_ query;
    metric_type_& metric;
};

/**
 *  @brief The code a call fails with, in the vocabulary the engine and every binding share.
 *
 *  Every enumerator takes its value from @c usearch_status_t in @c types.h, so the C++ mirror
 *  and the ABI cannot drift - there is nothing to keep in step and nothing to assert, and the
 *  crossing in @c src/ is a cast rather than a table.
 *
 *  The set describes the project's failures, not this tier's exits: several enumerators name
 *  conditions only a binding or a higher layer can see, and are never returned from here.
 *
 *  The failures fall into five categories, and each enumerator's line opens with its own:
 *  Resources, Input, State, Interruption and Defect. Any verb that allocates, binds a device or
 *  touches a file may also return a Resources status; any verb taking a progress callback may
 *  return @c cancelled_k. A verb's own block lists only what its contract adds.
 */
enum class [[nodiscard]] status_code_t : int {

    /** The call completed and any paired value is meaningful. */
    success_k = usearch_status_success_k,

    /** Resources: the underlying allocator failed to provide memory; retrying a smaller batch
     *  may succeed. */
    out_of_memory_k = usearch_status_out_of_memory_k,

    /** Input: shapes, entry counts, or output capacity disagree. */
    shape_mismatch_k = usearch_status_shape_mismatch_k,

    /** Input: a stride or packing no traversal can walk. */
    unsupported_layout_k = usearch_status_unsupported_layout_k,

    /** Input: a dtype, metric, or residency tag this build does not know. */
    unknown_kind_k = usearch_status_unknown_kind_k,

    /** State: a mutating verb on a structure that opens its checkpoint in place. */
    read_only_k = usearch_status_read_only_k,

    /** Resources: a file could not be opened, read, written, or parsed. */
    io_k = usearch_status_io_k,

    /** Resources: an accelerator runtime call failed - the device state should be treated as
     *  poisoned and the structure rebuilt. */
    device_k = usearch_status_device_k,

    /** Input: the serialized payload is truncated or does not describe this structure. */
    malformed_k = usearch_status_malformed_k,

    /** Defect: neither success nor a named failure was reported - a defect, not a state. */
    internal_k = usearch_status_internal_k,

    /** State: the structure reached a hard design ceiling, like the 2^32 ID space; retrying
     *  can't help. */
    overflow_k = usearch_status_overflow_k,

    /** State: the operation requires a prior successful @c reserve() -like initialization call. */
    uninitialized_k = usearch_status_uninitialized_k,

    /** State: the requested configuration contradicts an already-frozen one, like re-reserving
     *  with a different geometry; pass matching parameters or start a fresh structure. */
    config_mismatch_k = usearch_status_config_mismatch_k,

    /** State: a certified synchronization contract was violated by a concurrent operation;
     *  discard any produced output and retry in a quieter phase. */
    contended_k = usearch_status_contended_k,

    /** Interruption: a progress callback asked the operation to stop; it unwound without
     *  publishing, so the structure holds whatever it did before the call. */
    cancelled_k = usearch_status_cancelled_k,

    /** State: the verb is declared for every residency but this one does not implement it. */
    unsupported_k = usearch_status_unsupported_k,

    /** Interruption: the call was submitted deferred and is not final yet; never a final status. */
    deferred_k = usearch_status_deferred_k,

    /** Input: an argument breaks the verb's contract, like a required pointer left null. */
    invalid_argument_k = usearch_status_invalid_argument_k,
};

/** Why a call failed: a code recovery branches on, and an optional static note naming the broken
 *  invariant, step or resource, for logs and regression analysis. */
struct [[nodiscard]] status_t {
    status_code_t code = status_code_t::success_k;
    char const* note = nullptr;

    constexpr status_t() noexcept = default;
    constexpr status_t(status_code_t reason, char const* detail = nullptr) noexcept : code(reason), note(detail) {}
    constexpr bool succeeded() const noexcept { return code == status_code_t::success_k; }
    constexpr bool failed() const noexcept { return code != status_code_t::success_k; }
    friend constexpr bool operator==(status_t const& status, status_code_t code) noexcept {
        return status.code == code;
    }
};

static_assert(sizeof(status_t) == 2 * sizeof(void*) && std::is_trivially_copyable_v<status_t>,
              "a status is a code and a note pointer, returned in two registers");

/** Whether @p status reports success. */
constexpr bool succeeded(status_t status) noexcept { return status.succeeded(); }

/** Whether @p status reports failure. */
constexpr bool failed(status_t status) noexcept { return status.failed(); }

/** Keeps the first failure any thread reports into @p first, through the CPU class's reference. */
template <template <typename> class atomic_ref_template_>
void keep_first_failure(status_t& first, status_t status) noexcept {
    if (status.succeeded()) return;
    status_code_t unset = status_code_t::success_k;
    if (atomic_ref_template_<status_code_t>(first.code)
            .compare_exchange_strong(unset, status.code, std::memory_order_acq_rel, std::memory_order_relaxed))
        atomic_ref_template_<char const*>(first.note).store(status.note, std::memory_order_release);
}

/** Why @p listed cannot name the indexes of a reshard: @c invalid_argument_k at a null entry or one
 *  named twice. */
template <typename pointer_type_>
status_t listed_refusal(std::span<pointer_type_* const> listed) noexcept {
    for (std::size_t position = 0; position != listed.size(); ++position) {
        if (!listed[position]) return status_code_t::invalid_argument_k;
        for (std::size_t earlier = 0; earlier != position; ++earlier)
            if (listed[earlier] == listed[position]) return status_code_t::invalid_argument_k;
    }
    return status_code_t::success_k;
}

/**
 *  Copies @p source over @p destination; the sizes must agree.
 *
 *  @par Statuses:
 *  - @c config_mismatch_k The sizes differ.
 */
inline status_t copy_bytes(bytes_span_t destination, bytes_view_t source) noexcept {
    if (destination.size() != source.size()) return status_code_t::config_mismatch_k;
    if (!source.empty()) std::memcpy(destination.data(), source.data(), source.size());
    return status_code_t::success_k;
}

/** Rows @p first to @p first + @p count of a flat row-major @p matrix whose rows are @p row_bytes
 *  wide, or empty when the matrix holds fewer. */
template <typename bytes_type_>
bytes_type_ flat_rows(bytes_type_ matrix, std::size_t first, std::size_t count, std::size_t row_bytes) noexcept {
    std::size_t const begin = first * row_bytes, bytes = count * row_bytes;
    if (begin > matrix.size() || matrix.size() - begin < bytes) return {};
    return matrix.subspan(begin, bytes);
}

/** Whether a filtered search admits one candidate or passes over it - rejected nodes
 *  still route the walk, they just never enter the reported candidates. Mirrors
 *  @c usearch_admission_t value for value, so the two enums cannot drift. */
enum class admission_t : int {

    /** Skip the node; the walk still routes through it. */
    reject_k = usearch_reject_k,

    /** Report the node among the matches. */
    admit_k = usearch_admit_k,
};

/** Whether the operation a progress callback is watching continues or unwinds.
 *  Mirrors @c usearch_continuation_t value for value, so the two enums cannot drift. */
enum class continuation_t : int {

    /** Carry on to the next unit of work. */
    continue_k = usearch_continue_k,

    /** Unwind: the verb publishes nothing further and reports @c cancelled_k. */
    cancel_k = usearch_cancel_k,
};

/** Whether a device verb returns when its work is done, or once it is merely queued on its stream,
 *  which is how a sharded index overlaps its devices before one drain. */
enum class completion_t : int {

    /** Return once the work is finished and its outputs are readable. */
    blocking_k,

    /** Return once the work is queued; outputs stay indeterminate until a drain. */
    deferred_k,
};

/**
 *  @brief Static, English description of @p status. Never returns @c nullptr, never allocates.
 *  @note The fall-through sits after the @c switch rather than in a @c default: label, so adding
 *      an enumerator without a text here is a @c -Wswitch warning instead of silent prose.
 */
constexpr char const* status_to_string(status_t status) noexcept {
    switch (status.code) {
    case status_code_t::success_k: return "success";
    case status_code_t::out_of_memory_k: return "an allocation failed";
    case status_code_t::shape_mismatch_k: return "shapes, entry counts, or output capacity disagree";
    case status_code_t::unsupported_layout_k: return "a stride or packing no traversal can walk";
    case status_code_t::unknown_kind_k: return "a dtype, metric, or residency tag this build does not know";
    case status_code_t::read_only_k: return "a mutating verb on a structure opened in place";
    case status_code_t::io_k: return "a file could not be opened, read, written, or parsed";
    case status_code_t::device_k: return "an accelerator runtime call failed";
    case status_code_t::malformed_k: return "the payload is truncated or describes something else";
    case status_code_t::internal_k: return "the library reported neither success nor a failure";
    case status_code_t::overflow_k: return "a hard design ceiling was reached";
    case status_code_t::uninitialized_k: return "the structure needs a successful reservation first";
    case status_code_t::config_mismatch_k: return "the request contradicts the frozen configuration";
    case status_code_t::contended_k: return "a synchronization contract was violated concurrently";
    case status_code_t::cancelled_k: return "a progress callback asked the operation to stop";
    case status_code_t::unsupported_k: return "this residency does not implement the verb or its traversal";
    case status_code_t::deferred_k: return "the call was submitted deferred and is not final yet";
    case status_code_t::invalid_argument_k: return "an argument breaks the verb's contract";
    }
    return "an unrecognized status";
}

/** A result paired with the @c status_t explaining it; the value is only meaningful on
 *  @c success_k. A per-neighbor call that is not inlined pairs its value with a bare
 *  @c status_code_t instead, keeping the result at the value's size plus one code. */
template <typename value_type_, typename status_type_ = status_t>
struct [[nodiscard]] expected {
    using value_t = value_type_;

    value_type_ value;
    status_type_ status;

    explicit operator bool() const noexcept { return status == status_code_t::success_k; }
};

/** The face of @ref expected for reference results: there is no null reference, so the
 *  referenced object is stored as an address and @c value() binds it only on @c success_k. */
template <typename value_type_, typename status_type_>
struct [[nodiscard]] expected<value_type_&, status_type_> {
    value_type_* address;
    status_type_ status;

    value_type_& value() const noexcept { return *address; }
    explicit operator bool() const noexcept { return status == status_code_t::success_k; }
};

/** The factory of no seeding metric, over any allocator, for a search that walks once by its
 *  canonical score. */
struct unseeded_factory_t {
    template <typename allocator_type_>
    static expected<unseeded_t> operator()(allocator_type_ const&, std::size_t) noexcept {
        return {{}, status_code_t::success_k};
    }
};

/** A half-open interval of integer identifiers, iterable like the standard views -
 *  the unit callers partition work by, one contiguous run per core. */
template <typename index_type_ = std::size_t>
struct iota_view {

    /** The first identifier of the interval. */
    index_type_ first {0};

    /** One past the last identifier. */
    index_type_ bound {0};

    constexpr std::size_t size() const noexcept { return static_cast<std::size_t>(bound - first); }
    constexpr bool empty() const noexcept { return first == bound; }

    struct iterator {
        index_type_ value;

        constexpr index_type_ operator*() const noexcept { return value; }
        constexpr iterator& operator++() noexcept { return ++value, *this; }
        constexpr bool operator==(iterator const& other) const noexcept { return value == other.value; }
        constexpr bool operator!=(iterator const& other) const noexcept { return value != other.value; }
    };
    constexpr iterator begin() const noexcept { return {first}; }
    constexpr iterator end() const noexcept { return {bound}; }
};

/** A range over an indexed accessor: @c owner[position] for every position below @p count,
 *  so a caller reads @c for(auto element : range) rather than counting positions itself. */
template <typename owner_type_>
struct indexed_range {

    /** What the positions are read from, which the caller owns. */
    owner_type_ const* owner = nullptr;

    /** Positions the range covers, from zero. */
    std::size_t count = 0;

    constexpr std::size_t size() const noexcept { return count; }
    constexpr bool empty() const noexcept { return !count; }
    constexpr auto operator[](std::size_t position) const noexcept { return (*owner)[position]; }

    struct iterator {
        owner_type_ const* owner = nullptr;
        std::size_t position = 0;

        constexpr auto operator*() const noexcept { return (*owner)[position]; }
        constexpr iterator& operator++() noexcept { return ++position, *this; }
        constexpr bool operator==(iterator const& other) const noexcept { return position == other.position; }
        constexpr bool operator!=(iterator const& other) const noexcept { return position != other.position; }
    };
    constexpr iterator begin() const noexcept { return {owner, 0}; }
    constexpr iterator end() const noexcept { return {owner, count}; }
};

/** Moves neighbor IDs between ID spaces: an ID inside @p source_range moves to
 *  @c id-source_range.first+shift, every other ID folds onto @p sentinel, which a walk
 *  reads as naming no node. */
template <std::unsigned_integral id_type_>
constexpr void rebase_neighbors(std::span<id_type_> neighbors, iota_view<id_type_> source_range, id_type_ shift,
                                id_type_ sentinel) noexcept {
    for (id_type_& neighbor : neighbors)
        neighbor = source_range.first <= neighbor && neighbor < source_range.bound //
                       ? static_cast<id_type_>(neighbor - source_range.first + shift)
                       : sentinel;
}

/**
 *  @brief Packs the surviving IDs of each row of @p rows to its front and pads the tail with
 *      @p sentinel, writing @p first_row + row as a self-loop for a row nothing survived in.
 *
 *  A rebase folds every foreign ID onto the sentinel wherever it sat, and a concurrent walk
 *  reads a sentinel in slot 0 as a node locked by a live writer - which a loaded graph has none
 *  of, so it would spin forever. Compacting restores what a live index maintains: slot 0 is a
 *  real ID, and the sentinel only ever ends a row.
 */
template <std::unsigned_integral id_type_>
constexpr void compact_neighbors(std::span<id_type_> rows, std::size_t connectivity, id_type_ first_row,
                                 id_type_ sentinel) noexcept {
    if (!connectivity) return;
    assert(rows.size() % connectivity == 0 && "A partial row never matches the loop's exit");
    for (std::size_t row = 0; row * connectivity != rows.size(); ++row) {
        std::span<id_type_> const slots = rows.subspan(row * connectivity, connectivity);
        std::size_t kept = 0;
        for (std::size_t slot = 0; slot != connectivity; ++slot)
            if (slots[slot] != sentinel) slots[kept++] = slots[slot];
        if (!kept) slots[kept++] = static_cast<id_type_>(first_row + row);
        for (std::size_t slot = kept; slot != connectivity; ++slot) slots[slot] = sentinel;
    }
}

/** The concurrency environment a caller certifies for one operation. */
enum class synchronization_t : u32_t {

    /** Arbitrary readers & writers may be live - the safe default everywhere. */
    concurrent_k,

    /** Readers may be live, but no mutators: neighbor lists are read as plain memory -
     *  no fences - and the locked-node retry branches compile out entirely. */
    immutable_k,

    /** Sole ownership - nothing else touches the index, readers included. */
    exclusive_k,
};

/** How a search reaches the entries it scores, mirroring @c usearch_traversal_t. */
enum class traversal_t : u32_t {

    /** Walk the graph, scoring the entries the expansion reaches - approximate, the default. */
    walk_k = usearch_traversal_walk_k,

    /** Score every published entry - exact, ignoring the expansion factor. */
    scan_k = usearch_traversal_scan_k,
};

enum connectivity_t : u32_t {
    connectivity_unknown_k = 0,

    /** The minimal recommended graph connectivity level, expanding to 16x 32-bit neighbor IDs,
     *  exactly matching the ZMM register size and cache-line width on x86, but half of the width
     *  of coherency protocols of many CPUs and half the cache line width of many Arm CPUs. */
    connectivity_16_k = 16,

    /** The default recommended graph connectivity level, expanding to 32x 32-bit neighbor IDs,
     *  perfect for in-memory billion-scale search indexes. */
    connectivity_32_k = 32,

    /** The minimal recommended graph connectivity level for on-disk billion- and trillion-scale
     *  search indexes, matching the minimal 512-byte SSD sector size. */
    connectivity_128_k = 128,
};

/** The walk breadth a walk takes when its config asks for none, in every design and residency:
 *  twice the neighbors one node holds, since an insertion's candidates must hold every neighbor
 *  of the node and, as many again, the back-links its neighbors may point at it. */
constexpr std::size_t default_expansion_factor(std::size_t connectivity) noexcept { return connectivity * 2; }

/** Element types USearch speaks when exchanging payloads - NumKong's numeric dtypes
 *  plus the packed, opaque, identity and text families that interchange formats hold
 *  and a compute library has no place for. Every storage width also has a neutral
 *  spelling naming that many opaque bits, and every other spelling is an alias adding
 *  a reading to the same width; this enum is the USearch-side vocabulary every reader
 *  parses those spellings into. */
enum class dtype_t : u32_t {
    unknown_k = 0,

    // Floats, widest first
    f64_k,
    f32_k,
    bf16_k,
    f16_k,
    e5m2_k,
    e4m3_k,
    e3m2_k,
    e2m3_k,

    // Block-scaled floats
    nvfp4_k,

    // Signed integers
    i64_k,
    i32_k,
    i16_k,
    i8_k,
    i4x2_k,

    // Unsigned integers
    u64_k,
    u32_k,
    u16_k,
    u8_k,
    u4x2_k,
    u1x8_k,

    // Opaque bits
    b128_k,
    b64_k,
    b32_k,
    b16_k,
    b8_k,

    // Keys and text
    uuid_k,
    utf8_k,
};

/** The canonical spelling of @p dtype - the very strings interchange headers hold. */
constexpr char const* dtype_name(dtype_t dtype) noexcept {
    switch (dtype) {
    case dtype_t::f64_k: return "f64";
    case dtype_t::f32_k: return "f32";
    case dtype_t::bf16_k: return "bf16";
    case dtype_t::f16_k: return "f16";
    case dtype_t::e5m2_k: return "e5m2";
    case dtype_t::e4m3_k: return "e4m3";
    case dtype_t::e3m2_k: return "e3m2";
    case dtype_t::e2m3_k: return "e2m3";
    case dtype_t::nvfp4_k: return "nvfp4";
    case dtype_t::i64_k: return "i64";
    case dtype_t::i32_k: return "i32";
    case dtype_t::i16_k: return "i16";
    case dtype_t::i8_k: return "i8";
    case dtype_t::i4x2_k: return "i4x2";
    case dtype_t::u64_k: return "u64";
    case dtype_t::u32_k: return "u32";
    case dtype_t::u16_k: return "u16";
    case dtype_t::u8_k: return "u8";
    case dtype_t::u4x2_k: return "u4x2";
    case dtype_t::u1x8_k: return "u1x8";
    case dtype_t::b128_k: return "b128";
    case dtype_t::b64_k: return "b64";
    case dtype_t::b32_k: return "b32";
    case dtype_t::b16_k: return "b16";
    case dtype_t::b8_k: return "b8";
    case dtype_t::uuid_k: return "uuid";
    case dtype_t::utf8_k: return "utf8";
    case dtype_t::unknown_k: return "unknown";
    }
    return "unknown";
}

/** Parses a canonical dtype spelling - the reverse of @ref dtype_name - mapping
 *  anything unrecognized onto @c unknown_k. */
constexpr dtype_t dtype_named(std::string_view name) noexcept {
    if (name == "f64") return dtype_t::f64_k;
    if (name == "f32") return dtype_t::f32_k;
    if (name == "bf16") return dtype_t::bf16_k;
    if (name == "f16") return dtype_t::f16_k;
    if (name == "e5m2") return dtype_t::e5m2_k;
    if (name == "e4m3") return dtype_t::e4m3_k;
    if (name == "e3m2") return dtype_t::e3m2_k;
    if (name == "e2m3") return dtype_t::e2m3_k;
    if (name == "nvfp4") return dtype_t::nvfp4_k;
    if (name == "i64") return dtype_t::i64_k;
    if (name == "i32") return dtype_t::i32_k;
    if (name == "i16") return dtype_t::i16_k;
    if (name == "i8") return dtype_t::i8_k;
    if (name == "i4x2") return dtype_t::i4x2_k;
    if (name == "u64") return dtype_t::u64_k;
    if (name == "u32") return dtype_t::u32_k;
    if (name == "u16") return dtype_t::u16_k;
    if (name == "u8") return dtype_t::u8_k;
    if (name == "u4x2") return dtype_t::u4x2_k;
    if (name == "u1x8") return dtype_t::u1x8_k;
    if (name == "b128") return dtype_t::b128_k;
    if (name == "b64") return dtype_t::b64_k;
    if (name == "b32") return dtype_t::b32_k;
    if (name == "b16") return dtype_t::b16_k;
    if (name == "b8") return dtype_t::b8_k;
    if (name == "uuid") return dtype_t::uuid_k;
    if (name == "utf8") return dtype_t::utf8_k;
    return dtype_t::unknown_k;
}

/** Bits one element of @p dtype occupies - eight for a byte-wide one, four or one for
 *  the packed families, zero for the variable-length, block-scaled and unknown ones. */
constexpr std::size_t dtype_bits(dtype_t dtype) noexcept {
    switch (dtype) {
    case dtype_t::f64_k:
    case dtype_t::i64_k:
    case dtype_t::u64_k:
    case dtype_t::b64_k: return 64;
    case dtype_t::f32_k:
    case dtype_t::i32_k:
    case dtype_t::u32_k:
    case dtype_t::b32_k: return 32;
    case dtype_t::bf16_k:
    case dtype_t::f16_k:
    case dtype_t::i16_k:
    case dtype_t::u16_k:
    case dtype_t::b16_k: return 16;
    case dtype_t::e5m2_k:
    case dtype_t::e4m3_k:
    case dtype_t::e3m2_k:
    case dtype_t::e2m3_k:
    case dtype_t::i8_k:
    case dtype_t::u8_k:
    case dtype_t::b8_k:
    case dtype_t::utf8_k: return 8;
    case dtype_t::i4x2_k:
    case dtype_t::u4x2_k: return 4;
    case dtype_t::u1x8_k: return 1;
    case dtype_t::uuid_k:
    case dtype_t::b128_k: return 128;
    case dtype_t::nvfp4_k:
    case dtype_t::unknown_k: return 0;
    }
    return 0;
}

/** The fewest elements of a dtype that fill whole bytes, and those bytes. */
struct dtype_group_t {

    /** Elements one group holds. */
    std::size_t elements = 0;

    /** Bytes one group spans. */
    std::size_t bytes = 0;
};

/** The group of @p dtype: one element of a byte-wide one, a byte of a packed family, a block
 *  of 16 codes and its scale for @c nvfp4; zeros for the variable-length and unknown ones. */
constexpr dtype_group_t dtype_group(dtype_t dtype) noexcept {
    switch (dtype) {
    case dtype_t::i4x2_k:
    case dtype_t::u4x2_k: return {2, 1};
    case dtype_t::u1x8_k: return {8, 1};
    case dtype_t::nvfp4_k: return {16, 9};
    default: return dtype_bits(dtype) ? dtype_group_t {1, dtype_bits(dtype) / 8} : dtype_group_t {};
    }
}

/** Bytes one element of @p dtype occupies; zero for the packed families, whose elements
 *  share a byte, and for the unknown one. */
constexpr std::size_t dtype_bytes(dtype_t dtype) noexcept {
    std::size_t const bits = dtype_bits(dtype);
    return bits && bits % 8 == 0 ? bits / 8 : 0;
}

/** The prefix sums an irregular column addresses its rows through: one element count per
 *  node, ending at the column's own element total. */
struct prefix_sums_t {

    /** Element type of the sums - @c u32_k or @c u64_k. */
    dtype_t dtype = dtype_t::u64_k;

    /** Where the sums lie: in a SafeGraphs data segment, or on the medium of a persisted column. */
    iota_view<std::size_t> bytes;
};

/** One column of an index persisted on a medium: its elements, and how a row finds them. */
struct persisted_column_t {

    /** Type of every element: a key, a value element, or a neighbor ID; packed families such as
     *  @c u1x8 count their logical elements. */
    dtype_t dtype = dtype_t::unknown_k;

    /** Where the elements lie on the medium, in bytes. */
    iota_view<std::size_t> data;

    /** Logical elements in every row of a fixed-width column, and the bytes one such row spans,
     *  rounded up to whole bytes for packed families; both read only without @c offsets. */
    std::size_t row_width = 0;
    std::size_t row_bytes = 0;

    /** The @c nodes + 1 row prefix sums of a ragged column, @c u32 or @c u64 as Arrow's list and
     *  large-list offsets; absent for a fixed-width column. */
    std::optional<prefix_sums_t> offsets;
};

/** The three columns of an index persisted on a medium, whatever format laid them out. */
struct persisted_columns_t {

    /** Nodes every column holds; neighbor IDs at or past it are sentinels. */
    std::size_t nodes = 0;

    /** One key per node, a @c uuid key a single 16-byte element. */
    persisted_column_t keys;

    /** The values, fixed-width or ragged in the codec's elements. */
    persisted_column_t values;

    /** The neighbor IDs, a fixed degree or ragged lists. */
    persisted_column_t neighbors;
};

/** Returns 2^ @p exponent as a value of the requested unsigned type. */
template <typename result_type_>
constexpr result_type_ power_of_two(u32_t exponent) noexcept {
    return result_type_(1) << exponent;
}

/** Returns a mask selecting the lowest @p exponent bits, i.e. 2^ @p exponent - 1. */
template <typename result_type_>
constexpr result_type_ power_of_two_mask(u32_t exponent) noexcept {
    return (result_type_(1) << exponent) - result_type_(1);
}

/** @p value divided by @p divisor and rounded up, without the overflow <tt>value + divisor - 1</tt>
 *  risks near the limit. */
template <std::unsigned_integral integer_type_>
constexpr integer_type_ divide_round_up(integer_type_ value, std::type_identity_t<integer_type_> divisor) noexcept {
    return static_cast<integer_type_>(value / divisor + (value % divisor != 0));
}

/** Whether @p a times @p b exceeds what @p integer_type_ holds. */
template <std::unsigned_integral integer_type_>
constexpr bool wraps_on_multiply(integer_type_ a, std::type_identity_t<integer_type_> b) noexcept {
    return b != 0 && a > (std::numeric_limits<integer_type_>::max)() / b;
}

/** The smallest multiple of @p multiple at or above @p value; @p multiple must be non-zero. */
template <typename value_type_>
constexpr value_type_ round_up_to_multiple(value_type_ value, value_type_ multiple) noexcept {
    return divide_round_up(value, multiple) * multiple;
}

/** Rounds an allocation up to a multiple, refusing a result past the type's range. */
template <std::unsigned_integral integer_type_>
constexpr expected<integer_type_> checked_round_up_to_multiple(integer_type_ value,
                                                               std::type_identity_t<integer_type_> multiple) noexcept {
    if (!multiple) return {{}, status_code_t::config_mismatch_k};
    integer_type_ const units = divide_round_up(value, multiple);
    if (wraps_on_multiply(units, multiple)) return {{}, status_code_t::overflow_k};
    return {static_cast<integer_type_>(units * multiple), status_code_t::success_k};
}

/** @p value with its two bytes reversed. */
constexpr std::uint16_t reversed_bytes(std::uint16_t value) noexcept {
    return static_cast<std::uint16_t>((value << 8) | (value >> 8));
}

/** @p value with its four bytes reversed. */
constexpr std::uint32_t reversed_bytes(std::uint32_t value) noexcept {
    return (value << 24) | ((value & 0x0000FF00u) << 8) | ((value >> 8) & 0x0000FF00u) | (value >> 24);
}

/** @p value with its eight bytes reversed, as the two halves swapped and each reversed. */
constexpr std::uint64_t reversed_bytes(std::uint64_t value) noexcept {
    return (static_cast<std::uint64_t>(reversed_bytes(static_cast<std::uint32_t>(value))) << 32) |
           reversed_bytes(static_cast<std::uint32_t>(value >> 32));
}

/** @p value with its bytes in little-endian order, and the same call to read one back - the
 *  conversion is its own inverse, so one name serves both directions. A no-op where the host is
 *  already little-endian, and a @ref unum::usearch::utilities::reversed_bytes where it is not. */
template <typename value_type_>
constexpr value_type_ little_endian(value_type_ value) noexcept {
    static_assert(std::is_unsigned_v<value_type_>, "Byte order is only defined for unsigned integers");
    if constexpr (std::endian::native == std::endian::little) return value;
    else return reversed_bytes(value);
}

/** The smaller of @p first & @p second - @c std::min without the algorithm header's tax,
 *  named to also dodge the @c min macro of Windows headers. */
template <typename value_type_>
constexpr value_type_ min_of(value_type_ first, value_type_ second) noexcept {
    return second < first ? second : first;
}

/** The larger of @p first & @p second - the @c max twin of @ref min_of. */
template <typename value_type_>
constexpr value_type_ max_of(value_type_ first, value_type_ second) noexcept {
    return first < second ? second : first;
}

/** Adds two 32-bit sizes, clamping at the largest @c u32_t rather than wrapping. */
constexpr u32_t saturating_add(u32_t first, u32_t second) noexcept {
    u32_t const sum = first + second;
    return sum < first ? (std::numeric_limits<u32_t>::max)() : sum;
}

/** Multiplies two 32-bit sizes, clamping at the largest @c u32_t rather than wrapping. */
constexpr u32_t saturating_multiply(u32_t first, u32_t second) noexcept {
    u64_t const product = u64_t {first} * second;
    return product > (std::numeric_limits<u32_t>::max)() ? (std::numeric_limits<u32_t>::max)()
                                                         : static_cast<u32_t>(product);
}

/** @p value narrowed to @p narrow_type_, saturating at the greatest value it holds. */
template <std::unsigned_integral narrow_type_>
constexpr narrow_type_ saturating_narrow(std::uint64_t value) noexcept {
    return std::in_range<narrow_type_>(value) ? static_cast<narrow_type_>(value)
                                              : (std::numeric_limits<narrow_type_>::max)();
}

/** Nodes whose neighbors fill a walk's @p expansion candidates at @p connectivity neighbors per
 *  node, none while an index holds no geometry yet. */
template <typename count_type_>
constexpr count_type_ filling_nodes(count_type_ expansion, count_type_ connectivity) noexcept {
    return connectivity ? divide_round_up(expansion, connectivity) : count_type_ {0};
}

/** Nodes a walk expands per hop: @p concurrent_walks, the walks the hardware runs at once, divided
 *  among the @p unstarted_walks of its batch not yet started, at least one and at most
 *  @p filling_nodes. While a batch has more walks waiting than the hardware runs, every walk
 *  expands one node per hop. The width follows the walk's place in its batch alone, so the same
 *  batch walks alike every time. */
template <typename count_type_>
constexpr count_type_ walk_width(count_type_ concurrent_walks, count_type_ unstarted_walks,
                                 count_type_ filling_nodes) noexcept {
    count_type_ const walks = max_of<count_type_>(min_of(unstarted_walks, concurrent_walks), 1);
    return min_of(filling_nodes, max_of<count_type_>(concurrent_walks / walks, 1));
}

/** Outcome of one reachability audit, the same on every tier, layer and residency. */
struct reachability_t {

    /** Nodes published when the audit started - the population it judges; later insertions are not
     *  counted. */
    std::size_t audited_nodes = 0;

    /** Of those, the nodes a search reaches from its entry points - the searcher's view; where the
     *  audit draws one root, the entries of its strong component. */
    std::size_t reachable_nodes = 0;

    /** Depths the walk from the root took to converge. */
    std::size_t depth_from_root = 0;

    /** Depths the walk back toward the root took, where a health check walks both ways. */
    std::size_t depth_to_root = 0;

    /** Entries no reached entry links to. */
    std::size_t unlinked = 0;

    /** Entries linked to by fewer entries than they link to. */
    std::size_t underlinked = 0;

    /** Entries deeper than the depth holding the most entries. */
    std::size_t beyond_most_populated_depth = 0;

    /** Islands no entry outside them links into, and islands with no link out. */
    std::size_t unreached_islands = 0;
    std::size_t stranded_islands = 0;

    /** Components when direction is ignored. */
    std::size_t components = 0;
};

/** Folds another shard's audit in: populations add, and the depth is the deepest shard's, since a
 *  searcher waits for the last one. */
inline reachability_t& operator+=(reachability_t& into, reachability_t const& other) noexcept {
    into.audited_nodes += other.audited_nodes;
    into.reachable_nodes += other.reachable_nodes;
    into.depth_from_root = max_of(into.depth_from_root, other.depth_from_root);
    into.depth_to_root = max_of(into.depth_to_root, other.depth_to_root);
    into.unlinked += other.unlinked;
    into.underlinked += other.underlinked;
    into.beyond_most_populated_depth += other.beyond_most_populated_depth;
    into.unreached_islands += other.unreached_islands;
    into.stranded_islands += other.stranded_islands;
    into.components += other.components;
    return into;
}

/** The per-walk counters every traversal accumulates; results report one call's share as the
 *  difference of two snapshots. */
struct traversal_stats_t {

    /** Metric invocations, batched rounds counted once per scored candidate: the walks' and the two
     *  subsets below. */
    std::size_t computed_distances = 0;

    /** Frontier candidates whose neighbor lists were expanded. */
    std::size_t visited_members = 0;

    /** Re-seedings after the frontier drained prematurely - a connectivity signal. */
    std::size_t restarts = 0;

    /** Walks a scratch refusal ended early - ranked short, and on insertion wired thinner. */
    std::size_t saturated_walks = 0;

    /** Subset of @c computed_distances a selector spent pruning an inserted or re-selected node's
     *  own candidates. */
    std::size_t computed_distances_in_refines = 0;

    /** Subset of @c computed_distances spent back-linking: ranking a full neighbor list and the
     *  appended node against the list's owner, then re-selecting it. */
    std::size_t computed_distances_in_reverse_refines = 0;

    /** Hint keys no shard held an entry under. */
    std::size_t missing_hints = 0;

    /** Subset of @c computed_distances a search's seeding walk spent on sketches, ahead of its walk
     *  by the canonical score. */
    std::size_t computed_distances_in_seeding = 0;

    traversal_stats_t operator-(traversal_stats_t const& before) const noexcept {
        return {computed_distances - before.computed_distances,
                visited_members - before.visited_members,
                restarts - before.restarts,
                saturated_walks - before.saturated_walks,
                computed_distances_in_refines - before.computed_distances_in_refines,
                computed_distances_in_reverse_refines - before.computed_distances_in_reverse_refines,
                missing_hints - before.missing_hints,
                computed_distances_in_seeding - before.computed_distances_in_seeding};
    }

    /** Folds another walk's or thread's counters in, every one a spend that adds. */
    traversal_stats_t& operator+=(traversal_stats_t const& other) noexcept {
        computed_distances += other.computed_distances;
        visited_members += other.visited_members;
        restarts += other.restarts;
        saturated_walks += other.saturated_walks;
        computed_distances_in_refines += other.computed_distances_in_refines;
        computed_distances_in_reverse_refines += other.computed_distances_in_reverse_refines;
        missing_hints += other.missing_hints;
        computed_distances_in_seeding += other.computed_distances_in_seeding;
        return *this;
    }
};

/** Whether @p telemetry_type_ counts the distances a search's seeding walk spent on sketches. */
template <typename telemetry_type_>
concept a_seeding_telemetry_holder = requires(telemetry_type_ const& telemetry) {
    telemetry.computed_distances_in_seeding;
};

/** What one refinement round concluded, valued as the C verdicts are. */
enum class refine_verdict_t : u8_t {

    /** No round concluded: a report no round filled yet. */
    none_k = 0,

    /** The round changed some entry's link set, so another round can help. */
    improved_k,

    /** The round changed no entry's link set. */
    converged_k,

    /** The round lowered nothing while something stands, as full entries leave no slot. */
    stalled_k,

    /** The caller stopped the round. */
    stopped_k,
};

/** Where a refine or reshard plan stands, valued as the C phases are: the moves a reshard runs
 *  first, then a round's phases in their order, then NVMe's closing write. */
enum class phase_t : u8_t {

    /** The plan is bound to nothing yet, or a plan with no phase of its own. */
    none_k = 0,

    /** Source entries copied into their target with their links shifted. */
    copy_k,

    /** Graphs built over entries that arrived with no links, as NVMe parts and shards are. */
    build_k,

    /** A source's entries grown into one graph-local part per target. */
    partition_k,

    /** Every part's entries moved into its target with the links inside it rebased. */
    scatter_k,

    /** A reachability audit, opening or closing a round. */
    health_k,

    /** The islands an audit named linked through the root's component, without a distance. */
    heal_k,

    /** A seeded draw of the hubs a round gathers entries under. */
    hubs_k,

    /** Every entry filed under its nearest hub, again inside every neighborhood over capacity. */
    gather_k,

    /** Every neighborhood re-stitched in one core's cache. */
    restitch_k,

    /** Island entries linked by walks from the root. */
    reach_k,

    /** What the moves or rounds produced, filed where it lands: a split's keys, or NVMe parts. */
    write_k,

    /** Nothing is pending. */
    done_k,
};

/** Outcome of one refinement or heal pass: every count means the same in every family, layer and
 *  residency. */
struct [[nodiscard]] refine_report_t {

    /** Nodes re-selected: every node of a round, or the planned nodes, then the fresh nodes of
     *  every later pass, then the islands of every heal pass. */
    std::size_t reselected_nodes = 0;

    /** Of those, the nodes whose neighbor set changed: a round counts any link added or dropped, a
     *  pass a member gained; order never counts, nor does a back-link's re-selection of a node the
     *  pass did not re-select. */
    std::size_t changed_nodes = 0;

    /** Nodes the first audit did not reach both ways, counted once. */
    std::size_t islands_found = 0;

    /** Links written between an island and a node the audit reached both ways, summed across
     *  audits. */
    std::size_t islands_reconnected = 0;

    /** Tiles of target rows the sweeps collected links into. */
    std::size_t swept_tiles = 0;

    /** Links the sweeps collected from the walked rows into their targets' merges. */
    std::size_t swept_links = 0;

    /** Neighborhoods the round re-stitched, and the widest one's entries. */
    std::size_t neighborhoods = 0;
    std::size_t widest_neighborhood = 0;

    /** Links the round added, and links it dropped. */
    std::size_t added_links = 0;
    std::size_t dropped_links = 0;

    /** What the round concluded; none for a pass that runs no round. */
    refine_verdict_t verdict = refine_verdict_t::none_k;

    /** The health check opening the round. */
    reachability_t opening;

    /** The health check closing the heal, as a fresh health audit right after would take it. */
    reachability_t reachability;

    /** The re-selection walks' and back-links' spend. */
    traversal_stats_t traversal_stats;

    /** Folds another pass or shard in: every count is a population or a spend and adds, the
     *  widest neighborhood excepted, and the audits fold as @c reachability_t does. */
    refine_report_t& operator+=(refine_report_t const& other) noexcept {
        reselected_nodes += other.reselected_nodes;
        changed_nodes += other.changed_nodes;
        islands_found += other.islands_found;
        islands_reconnected += other.islands_reconnected;
        swept_tiles += other.swept_tiles;
        swept_links += other.swept_links;
        neighborhoods += other.neighborhoods;
        widest_neighborhood = max_of(widest_neighborhood, other.widest_neighborhood);
        added_links += other.added_links;
        dropped_links += other.dropped_links;
        // A stop anywhere stops the whole; else one shard improving is enough for another round,
        // and a report no round filled yields to any that one did.
        auto const rank = [](refine_verdict_t verdict) noexcept {
            constexpr u8_t ranks_k[] = {0, 3, 1, 2, 4};
            return ranks_k[std::to_underlying(verdict)];
        };
        if (rank(other.verdict) > rank(verdict)) verdict = other.verdict;
        opening += other.opening;
        reachability += other.reachability;
        traversal_stats += other.traversal_stats;
        return *this;
    }
};

/** The tail slots of a full neighbor list a heal may give up to islands, which spread over them by
 *  ID so islands sharing a list end apart: the farther half, keeping the nearer half that holds
 *  search and slot 0, and nothing in a single-neighbor list. */
template <typename size_type_>
constexpr size_type_ heal_spread(size_type_ connectivity) noexcept {
    return connectivity / 2;
}

/** Hubs one gather over @p entries entries draws: as many as make a neighborhood half its
 *  @p neighborhood_capacity on average, at most @p hubs_per_draw, and no more than the entries a
 *  @c u16_t tag tells apart. */
constexpr std::size_t round_hubs(std::size_t entries, std::size_t hubs_per_draw,
                                 std::size_t neighborhood_capacity) noexcept {
    constexpr std::size_t numbered_k = std::size_t {(std::numeric_limits<u16_t>::max)()} + 1;
    if (!entries) return 0;
    return min_of(min_of(hubs_per_draw, divide_round_up(2 * entries, neighborhood_capacity)), numbered_k);
}

/** Whether any index @p first names is also among @p second: a source among the targets of a cut,
 *  which would empty a target it fills. */
template <typename first_type_, typename second_type_>
constexpr bool lists_share(first_type_ const& first, second_type_ const& second) noexcept {
    for (auto const* listed : first)
        for (auto const* other : second)
            if (listed == other) return true;
    return false;
}

/** Hubs a round's first gather over @p entries entries draws: about the square root of the
 *  neighborhoods @ref round_hubs would fill, so every entry scores about twice that across this
 *  gather and the one inside its own neighborhood, rather than a whole pack. */
constexpr std::size_t round_first_hubs(std::size_t entries, std::size_t hubs_per_draw,
                                       std::size_t neighborhood_capacity) noexcept {
    if (!entries) return 0;
    std::size_t const neighborhoods = divide_round_up(2 * entries, neighborhood_capacity);
    std::size_t root = 1;
    while (root * root < neighborhoods && root < hubs_per_draw) ++root;
    return round_hubs(entries, root, neighborhood_capacity);
}

/** What a round that reached its closing health check concludes: stopped as its caller left it,
 *  converged when it changed no entry's link set, improved otherwise. */
constexpr refine_verdict_t concluded_verdict(refine_report_t const& report) noexcept {
    if (report.verdict == refine_verdict_t::stopped_k) return report.verdict;
    return report.changed_nodes ? refine_verdict_t::improved_k : refine_verdict_t::converged_k;
}

/** The position of a round's @p phase among its seven, from the opening health check through the
 *  closing one to the reach and heals past it: a health check following no phase opens the round,
 *  one following any other closes it; zero outside a round's phases. */
constexpr std::size_t round_ordinal(phase_t phase, phase_t swept_after) noexcept {
    std::size_t const health = static_cast<std::size_t>(phase_t::health_k);
    std::size_t const closing = static_cast<std::size_t>(phase_t::restitch_k) - health + 2;
    bool const opening = swept_after == phase_t::none_k;
    if (phase == phase_t::health_k) return opening ? 1 : closing;
    if (phase == phase_t::reach_k || (!opening && phase == phase_t::heal_k)) return closing + 1;
    if (phase < phase_t::heal_k || phase > phase_t::restitch_k) return 0;
    return static_cast<std::size_t>(phase) - health + 1;
}

/** Units of one phase, done and in all, as a progress callback hears them. */
struct phase_units_t {
    std::size_t completed = 0;
    std::size_t total = 0;
};

/** Units of the phase the first rounding plan of @p plans is in, summed over the plans in that
 *  phase, which @c ordinal tells apart, the opening health check from the closing one; none while
 *  no plan rounds. Shards drift apart - a health check takes one barrier per depth of its own, a
 *  gather repeats while a neighborhood overflows, a shard heals after its closing check - so a sum
 *  over every plan would mix units of different phases. */
template <typename plans_type_>
phase_units_t lead_phase_units(plans_type_ const& plans) noexcept {
    phase_units_t units;
    std::size_t lead = 0;
    for (auto const& plan : plans) {
        if (!plan.rounding()) continue;
        if (!lead) lead = plan.ordinal();
        if (plan.ordinal() == lead) units.completed += plan.completed(), units.total += plan.total();
    }
    return units;
}

/** A plan that moves entries before its rounds, as a reshard's does. */
template <typename plan_type_>
concept a_moving_plan = requires(plan_type_ const& plan) {
    { plan.moving() } -> std::same_as<bool>;
};

/** Whether any of @p plans still moves entries, which a cancel never stops half way. */
template <typename plans_type_>
bool any_plan_moves(plans_type_ const& plans) noexcept {
    if constexpr (a_moving_plan<typename plans_type_::value_type>)
        for (auto const& plan : plans)
            if (plan.moving()) return true;
    return false;
}

/** Whether every one of @p plans still moves entries, so none has published any yet; never for
 *  plans that move none, nor for an empty list. */
template <typename plans_type_>
bool every_plan_moves(plans_type_ const& plans) noexcept {
    std::size_t moving = 0;
    if constexpr (a_moving_plan<typename plans_type_::value_type>)
        for (auto const& plan : plans) moving += plan.moving();
    return moving && moving == plans.size();
}

/** The nodes that @p node_id walks across first in round @p round of merging @p parts parts, whose
 *  ascending @p part_bases start below @p nodes: the neighboring group of <tt>2^round</tt> parts,
 *  or none when no group neighbors its own. */
template <typename node_id_type_>
constexpr iota_view<node_id_type_> part_across(node_id_type_ const* part_bases, std::size_t parts, std::size_t round,
                                               node_id_type_ nodes, node_id_type_ node_id) noexcept {
    std::size_t part = 0;
    while (part + 1 < parts && part_bases[part + 1] <= node_id) ++part;
    std::size_t const first = ((part >> round) ^ 1u) << round, bound = first + (std::size_t {1} << round);
    if (first >= parts) return {};
    return {part_bases[first], bound < parts ? part_bases[bound] : nodes};
}

/** The part among the ascending @p part_bases that holds @p node_id: the last base at or below it,
 *  the first part when none is. */
template <typename node_id_type_>
constexpr std::size_t part_of(std::span<node_id_type_ const> part_bases, node_id_type_ node_id) noexcept {
    std::size_t part = 0;
    while (part + 1 < part_bases.size() && part_bases[part + 1] <= node_id) ++part;
    return part;
}

/**
 *  @brief The first position in the @p values, ascending under @p comparator, not ordered before
 *      @p value - @c std::lower_bound re-spelled in ten lines, so headers don't drag in the
 *      algorithm header, one of the heaviest includes on the compile-health charts.
 *  @see https://artificial-mind.net/projects/compile-health/
 */
template <typename value_type_, typename comparator_type_ = std::less<void>>
constexpr value_type_* lower_bound(std::span<value_type_> values, std::type_identity_t<value_type_> const& value,
                                   comparator_type_ comparator = {}) noexcept {
    value_type_* first = values.data();
    std::size_t count = values.size();
    while (count) {
        std::size_t const half = count / 2;
        value_type_* const middle = first + half;
        bool const is_before = comparator(*middle, value);
        first = is_before ? middle + 1 : first;
        count = is_before ? count - half - 1 : half;
    }
    return first;
}

/**
 *  @brief Converts any contiguous vector-like container - NumKong views & spans included -
 *      into the STL hand-off shape, preserving the element's constness.
 *
 *  Two NumKong properties make a blind conversion unsafe, so both are guarded without this
 *  header ever including NumKong: packed sub-byte scalars report their @b logical dimension
 *  count through @c size(), exceeding their storage count, and are rejected at compile time
 *  through their own @c component_t reflection; strided views violate the contiguity that
 *  @c std::span assumes, and are rejected by the assertion.
 */
template <typename vector_type_>
    requires requires(vector_type_ const& vector) {
        vector.data();
        vector.size();
    }
constexpr auto to_span(vector_type_ const& vector) noexcept {
    using value_t = std::remove_pointer_t<decltype(vector.data())>;
    using scalar_t = std::remove_const_t<value_t>;
    if constexpr (requires { typename scalar_t::component_t; })
        static_assert(                                                //
            std::is_same_v<scalar_t, typename scalar_t::component_t>, //
            "Packed sub-byte scalars size themselves in logical "     //
            "dimensions, not storage values, so they cannot form a span");
    if constexpr (requires { vector.stride_bytes(); })
        assert(static_cast<std::size_t>(vector.stride_bytes()) == sizeof(value_t));
    return std::span<value_t> {vector.data(), vector.size()};
}

/**
 *  @brief The writable sibling of @ref unum::usearch::utilities::to_span, for a run the caller owns
 *      and fills; named apart rather than overloaded, since an overload would silently hand a
 *      mutable span to every existing caller holding a non-const run.
 *  @sa @c std::as_bytes and @c std::as_writable_bytes, which separate the same pair.
 */
template <typename vector_type_>
    requires requires(vector_type_& vector) {
        vector.data();
        vector.size();
    }
constexpr auto to_writable_span(vector_type_& vector) noexcept {
    using value_t = std::remove_pointer_t<decltype(vector.data())>;
    return std::span<value_t> {vector.data(), vector.size()};
}

/** The character sibling of @c to_span: any contiguous run of @c char as a view. */
template <typename characters_type_>
    requires requires(characters_type_ const& characters) {
        { characters.data() } -> std::convertible_to<char const*>;
        characters.size();
    }
constexpr std::string_view to_string_view(characters_type_ const& characters) noexcept {
    return std::string_view {characters.data(), characters.size()};
}

/** Any entry pairing a graph-local @c node_id with a @c distance - the shape that
 *  search results share across index designs. */
template <typename entry_type_>
concept a_scored_node = requires(entry_type_ entry) {
    entry.node_id;
    entry.distance;
};

/** A two-stage save or load in flight: move-only and never assigned over, its tasks handed to
 *  threads one at a time, spent by @c finish. */
template <typename plan_type_>
concept an_index_plan = std::move_constructible<plan_type_> && !std::copy_constructible<plan_type_> &&
                        !std::is_copy_assignable_v<plan_type_> && !std::is_move_assignable_v<plan_type_> &&
                        requires(plan_type_ plan) {
                            plan.tasks().size();
                            { plan.finish() } noexcept -> std::same_as<status_t>;
                        };

/** Entries taken against a ceiling: move-only, released by its own death unless consumed. */
template <typename claim_type_>
concept an_index_claim = std::move_constructible<claim_type_> && !std::copy_constructible<claim_type_> &&
                         requires(claim_type_ claim) {
                             { claim.entries() } noexcept -> std::same_as<std::size_t>;
                             { claim.consume() } noexcept;
                         };

/** @brief The protocol every dense index answers, at one shard and across many: the verbs a
 *      sharded layer drives its shards by, and the plans they hand out. */
template <typename index_type_>
concept an_index_family = an_index_plan<typename index_type_::save_plan_t> &&
                          an_index_plan<typename index_type_::load_plan_t> &&
                          requires(index_type_& index, index_type_ const& constant) {
                              { constant.size() } noexcept -> std::same_as<std::size_t>;
                              { constant.capacity() } noexcept -> std::same_as<std::size_t>;
                              {
                                  index.reserve(typename index_type_::reserve_capacity_t {})
                              } noexcept -> std::same_as<expected<std::size_t>>;
                          };

/** Orders distances nearest first, with -0 before +0 and all NaNs tied after +Inf. */
template <std::totally_ordered distance_type_>
constexpr std::weak_ordering compare_distances(distance_type_ first, distance_type_ second) noexcept {
    if constexpr (std::floating_point<distance_type_>) {
        bool const first_nan = first != first, second_nan = second != second;
        if (first_nan || second_nan) return first_nan <=> second_nan;
    }
    return std::strong_order(first, second);
}

/** Break distance ties by locator so the ranking is independent of arrival order. */
template <std::totally_ordered locator_type_, std::totally_ordered distance_type_>
constexpr bool closer_ranked(distance_type_ distance, locator_type_ const& locator, distance_type_ other_distance,
                             locator_type_ const& other) noexcept {
    std::weak_ordering const order = compare_distances(distance, other_distance);
    return order == 0 ? locator < other : order < 0;
}

/**
 *  @brief Merges the ascending @p results of one search into the caller's bounded ranking,
 *      keeping it ascending by distance, each tie after the hits already ranked.
 *
 *  Indexes store no keys, so IDs are translated into the caller's key space on the way in -
 *  letting several sub-indexes with colliding ID spaces, like one per memory domain, gather
 *  into one shared buffer. The parallel spans' common length is the ranking's capacity.
 *
 *  @param[in] results One index's search results, ascending by distance.
 *  @param[in] keys_of_ids Any ID-to-key mapping with @c operator[] - a flat array, a raw
 *      pointer, or a custom type.
 *  @param[in,out] keys Keys of the ranking, already holding @p old_count hits from other indexes.
 *  @param[in,out] distances Distances of the same ranking, parallel to @p keys.
 *  @param[in] old_count Hits already in the ranking before this merge.
 *  @return The merged hit count, never exceeding the capacity.
 */
template <a_scored_node entry_type_, typename keys_of_ids_type_, typename key_type_,
          std::totally_ordered distance_type_>
std::size_t merge_search_results(std::span<entry_type_ const> results, keys_of_ids_type_ const& keys_of_ids,
                                 std::span<key_type_> keys, std::span<distance_type_> distances,
                                 std::size_t old_count) noexcept {
    static_assert(std::is_trivially_copyable_v<key_type_> && std::is_trivially_copyable_v<distance_type_>,
                  "The ranking is shifted with `memmove`, so both spans must hold trivial types");
    std::size_t const max_count = keys.size() < distances.size() ? keys.size() : distances.size();
    std::size_t merged_count = old_count;
    for (std::size_t hit = 0; hit != results.size(); ++hit) {
        entry_type_ const& scored = results[hit];
        distance_type_ const distance = static_cast<distance_type_>(scored.distance);
        auto const not_after = [](distance_type_ ranked, distance_type_ arriving) noexcept {
            return compare_distances(ranked, arriving) <= 0;
        };
        std::size_t const offset = lower_bound(distances.subspan(0, merged_count), distance, not_after) -
                                   distances.data();
        if (offset == max_count) break; // Results are ascending - every later hit is worse.

        std::size_t const count_worse = merged_count - offset - (max_count == merged_count);
        std::memmove(keys.data() + offset + 1, keys.data() + offset, count_worse * sizeof(key_type_));
        std::memmove(distances.data() + offset + 1, distances.data() + offset, count_worse * sizeof(distance_type_));
        keys[offset] = keys_of_ids[scored.node_id];
        distances[offset] = distance;
        merged_count += merged_count != max_count;
    }
    return merged_count;
}

/**
 *  @brief Keeps @p locator at @p distance in a ranking held as a max-heap of the @p kept leading
 *      pairs of @p locators and @p ranked under @ref closer_ranked, replacing the farthest once
 *      full, and moves @p threshold to the farthest kept once full.
 *
 *  The spans' common length is the ranking's capacity. A caller hands it only what reaches
 *  @p threshold, so a ranking filling up under a starting reach leaves the reach in place; a full
 *  one drops a tie with its farthest that does not rank before it.
 */
template <std::totally_ordered locator_type_, std::totally_ordered distance_type_>
void keep_ranked(std::span<locator_type_> locators, std::span<distance_type_> ranked, u32_t& kept,
                 distance_type_& threshold, locator_type_ const& locator, distance_type_ distance) noexcept {
    std::size_t const wanted = ranked.size();
    std::size_t slot = 0;
    if (kept != wanted)
        for (slot = kept++; slot;) {
            std::size_t const parent = (slot - 1) / 2;
            if (!closer_ranked(ranked[parent], locators[parent], distance, locator)) break;
            locators[slot] = locators[parent], ranked[slot] = ranked[parent];
            slot = parent;
        }
    else if (closer_ranked(distance, locator, ranked[0], locators[0]))
        for (std::size_t child = 1; child < wanted; child = slot * 2 + 1) {
            if (child + 1 < wanted &&
                closer_ranked(ranked[child], locators[child], ranked[child + 1], locators[child + 1]))
                ++child;
            if (!closer_ranked(distance, locator, ranked[child], locators[child])) break;
            locators[slot] = locators[child], ranked[slot] = ranked[child];
            slot = child;
        }
    else return;
    locators[slot] = locator, ranked[slot] = distance;
    if (kept == wanted) threshold = ranked[0];
}

/** Inserts @p locator at @p distance into a ranking of the @p merged leading pairs of @p locators
 *  and @p distances, ascending under @ref closer_ranked, dropping the farthest of a full one, as
 *  rankings kept by @ref keep_ranked merge; answers the pairs merged after. */
template <std::totally_ordered locator_type_, std::totally_ordered distance_type_>
std::size_t merge_ranked(std::span<locator_type_> locators, std::span<distance_type_> distances, std::size_t merged,
                         locator_type_ const& locator, distance_type_ distance) noexcept {
    std::size_t const wanted = distances.size();
    if (merged == wanted && !closer_ranked(distance, locator, distances[wanted - 1], locators[wanted - 1]))
        return merged;
    std::size_t position = merged == wanted ? wanted - 1 : merged++;
    for (; position && closer_ranked(distance, locator, distances[position - 1], locators[position - 1]); --position)
        locators[position] = locators[position - 1], distances[position] = distances[position - 1];
    locators[position] = locator, distances[position] = distance;
    return merged;
}

/** Tag: a capped monitored wait - re-checks on its own after a bounded pause. */
struct wait_capped_t {};

/**
 *  @brief Portable spin-wait baseline with the same call shape as ForkUnion's hardware wait
 *      monitors, like @c fu::x86_tpause_t, @c fu::arm64_wfet_t, and @c fu::riscv64_wrs_t.
 *
 *  Ignores the watched word and returns at once, so the loop re-checks it - correctness never
 *  depends on the waiter, only latency and power do. It watches an in-place word, like the node
 *  locks living inside node records, by its address and the bit pattern last observed: the
 *  currency the address-armed hardware waits - @c UMWAIT, @c WFET, @c WRS - take. The waiting
 *  bound (capped or uncapped) arrives as an arbitrary tag type.
 */
struct dummy_waiter_t {
    template <typename value_type_, typename thread_index_type_, typename bound_type_ = wait_capped_t>
    static void operator()(value_type_ const*, value_type_, thread_index_type_, bound_type_ = {}) noexcept {}
};

/** The compiled-out cache hints, the default everywhere: a prefetcher over them hints nothing. */
struct dummy_cache_hints_t {};

/** The line tags a cache-hints type takes, and whether it emits any hint; the ForkUnion bridge
 *  specializes it for ForkUnion's hints. */
template <typename cache_hints_type_>
struct cache_line_tags;

template <>
struct cache_line_tags<dummy_cache_hints_t> {
    inline static constexpr bool prefetches_k = false;
};

/**
 *  @brief Streams whole objects toward the core or away from it through @p cache_hints_type_, a
 *      line at a time.
 *
 *  Engines build it from the raw hints @c src/ picks and the line bytes it reads once per machine.
 *  Over hints that emit nothing, @c prefetches_k is false, so a walk skips the loads that only fed
 *  it.
 */
template <typename cache_hints_type_>
struct object_prefetcher {
    using tags_t = cache_line_tags<cache_hints_type_>;
    inline static constexpr bool prefetches_k = tags_t::prefetches_k;

    std::size_t line_bytes = default_alignment_k;

    /** Pulls @p bytes from @p address into this core's L2 with read intent. */
    void prefetch(void const* address, std::size_t bytes) const noexcept {
        if constexpr (prefetches_k) hint_(address, bytes, tags_t::prefetch_k);
    }

    /** Pushes @p bytes from @p address away from this core, toward the last-level cache. */
    void demote(void const* address, std::size_t bytes) const noexcept {
        if constexpr (prefetches_k) hint_(address, bytes, tags_t::demote_k);
    }

    /** Pulls @p bytes from @p address toward this core with write intent. */
    void promote(void const* address, std::size_t bytes) const noexcept {
        if constexpr (prefetches_k) hint_(address, bytes, tags_t::promote_k);
    }

  private:
    template <typename tag_type_>
    void hint_(void const* address, std::size_t bytes, tag_type_ tag) const noexcept {
        for (std::size_t offset = 0; offset < bytes; offset += line_bytes)
            cache_hints_type_ {}(static_cast<byte_t const*>(address) + offset, tag);
    }
};

/**
 *  @brief The standard's @c std::atomic_ref with the verbs the core calls past it, spelled as
 *      ForkUnion's references spell them, so either binds the same @c atomic_ref_template_.
 *
 *  The core builds on the standard library alone, so this is its default; @c src/ swaps in the
 *  instruction-set references. The extremal and bounded verbs are read-first compare-exchange
 *  loops: a word that already refuses returns without writing, so losers never take the line.
 *  The no-return verbs discard the result, which the compiler lowers to the store-only
 *  instruction where the target has one.
 */
template <typename value_type_>
struct standard_atomic_ref {
    explicit standard_atomic_ref(value_type_& word) noexcept : word_(word) {}

    value_type_ load(std::memory_order order = std::memory_order_seq_cst) const noexcept { return word_.load(order); }
    void store(value_type_ desired, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        word_.store(desired, order);
    }
    value_type_ exchange(value_type_ desired, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return word_.exchange(desired, order);
    }

    bool compare_exchange_strong(value_type_& expected, value_type_ desired, std::memory_order success,
                                 std::memory_order failure) const noexcept {
        return word_.compare_exchange_strong(expected, desired, success, failure);
    }
    bool compare_exchange_weak(value_type_& expected, value_type_ desired, std::memory_order success,
                               std::memory_order failure) const noexcept {
        return word_.compare_exchange_weak(expected, desired, success, failure);
    }
    bool compare_exchange_strong(value_type_& expected, value_type_ desired,
                                 std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return word_.compare_exchange_strong(expected, desired, order);
    }
    bool compare_exchange_weak(value_type_& expected, value_type_ desired,
                               std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return word_.compare_exchange_weak(expected, desired, order);
    }

    value_type_ fetch_add(value_type_ operand, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return word_.fetch_add(operand, order);
    }
    value_type_ fetch_sub(value_type_ operand, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return word_.fetch_sub(operand, order);
    }
    value_type_ fetch_and(value_type_ mask, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return word_.fetch_and(mask, order);
    }
    value_type_ fetch_or(value_type_ bits, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return word_.fetch_or(bits, order);
    }

    /** C++26's @c fetch_max: the value held before, whether or not the operand replaced it. */
    value_type_ fetch_max(value_type_ operand, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        value_type_ observed = word_.load(std::memory_order_acquire);
        while (observed < operand &&
               !word_.compare_exchange_weak(observed, operand, acquiring_(order), std::memory_order_acquire)) {}
        return observed;
    }

    /** Adds @p operand only if the sum stays at most @p limit, returning the value held before; the
     *  caller learns the outcome from <tt>observed + operand &lt;= limit</tt>. */
    value_type_ fetch_add_if_at_most(value_type_ operand, value_type_ limit,
                                     std::memory_order order = std::memory_order_seq_cst) const noexcept {
        value_type_ observed = word_.load(std::memory_order_acquire);
        while (observed <= limit && limit - observed >= operand &&
               !word_.compare_exchange_weak(observed, static_cast<value_type_>(observed + operand), acquiring_(order),
                                            std::memory_order_acquire)) {}
        return observed;
    }

    void store_add(value_type_ operand, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        word_.fetch_add(operand, order);
    }
    void store_sub(value_type_ operand, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        word_.fetch_sub(operand, order);
    }
    void set_bits(value_type_ bits, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        word_.fetch_or(bits, order);
    }
    void clear_bits(value_type_ bits, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        word_.fetch_and(static_cast<value_type_>(~bits), order);
    }

    /** Sets or clears bit @p bit, below the word's width, returning whether it was set before: a
     *  claim exactly one of several racing callers wins. */
    bool fetch_test_and_set_bit(unsigned bit, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return (word_.fetch_or(static_cast<value_type_>(value_type_ {1} << bit), order) >> bit) & 1;
    }
    bool fetch_test_and_reset_bit(unsigned bit, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return (word_.fetch_and(static_cast<value_type_>(~(value_type_ {1} << bit)), order) >> bit) & 1;
    }
    void store_max(value_type_ operand, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        fetch_max(operand, order);
    }

    /** Lowers the word to @p operand when it holds more, discarding what it held. */
    void store_min(value_type_ operand, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        value_type_ observed = word_.load(std::memory_order_acquire);
        while (operand < observed &&
               !word_.compare_exchange_weak(observed, operand, acquiring_(order), std::memory_order_acquire)) {}
    }

    /** Subtracts @p operand only if the difference stays at least @p floor, returning the value
     *  held before; the caller learns the outcome from <tt>observed - operand &gt;= floor</tt>. */
    value_type_ fetch_sub_if_at_least(value_type_ operand, value_type_ floor,
                                      std::memory_order order = std::memory_order_seq_cst) const noexcept {
        value_type_ observed = word_.load(std::memory_order_acquire);
        while (observed >= floor && observed - floor >= operand &&
               !word_.compare_exchange_weak(observed, static_cast<value_type_>(observed - operand), acquiring_(order),
                                            std::memory_order_acquire)) {}
        return observed;
    }

  private:
    std::atomic_ref<value_type_> word_;

    // GCC refuses a relaxed success beside the acquiring failure the read-first loops take.
    static constexpr std::memory_order acquiring_(std::memory_order order) noexcept {
        return order == std::memory_order_relaxed || order == std::memory_order_consume ? std::memory_order_acquire
                                                                                        : order;
    }
};

/** Loads a word down a const path: @c std::atomic_ref binds no const word before C++26's P3323,
 *  so this one reference casts the constness away and only ever loads. */
template <typename value_type_>
struct standard_atomic_ref<value_type_ const> {
    explicit standard_atomic_ref(value_type_ const& word) noexcept : word_(const_cast<value_type_&>(word)) {}

    value_type_ load(std::memory_order order = std::memory_order_seq_cst) const noexcept { return word_.load(order); }

  private:
    std::atomic_ref<value_type_> word_;
};

/** The compiled-out default for optional callbacks, like an insertion's assigned-ID
 *  observer: accepts any arguments and does nothing. */
struct dummy_callback_t {
    template <typename... args_types_>
    static void operator()(args_types_&&...) noexcept {}
};

/** The compiled-out default filter: admits anything it is asked about. Walks key on its
 *  @b type to skip the filtered machinery whole, so passing it explicitly costs nothing and
 *  answers the same. */
struct dummy_predicate_t {
    template <typename... args_types_>
    static constexpr admission_t operator()(args_types_&&...) noexcept {
        return admission_t::admit_k;
    }

    template <typename item_type_, std::size_t extent_>
    static constexpr void operator()(std::span<item_type_ const, extent_>,
                                     std::span<admission_t, extent_> admissions) noexcept {
        for (admission_t& admission : admissions) admission = admission_t::admit_k;
    }
};

/** Lanes in a quad, what a predicate hears per call: the candidates one scoring round ranks
 *  together. */
inline constexpr std::size_t quad_lanes_k = 4;

/** The lanes one quad holds, one @p value_type_ each. */
template <typename value_type_>
using quad = std::array<value_type_, quad_lanes_k>;

/** Calls @p body with @p count, at most @p limit_, as its compile-time extent, so whatever the body
 *  sizes by that extent has a static size; a zero @p count calls nothing. */
template <std::size_t limit_, typename body_type_>
inline void with_static_extent(std::size_t count, body_type_&& body) noexcept {
    [&]<std::size_t... extents_>(std::index_sequence<extents_...>) noexcept {
        [[maybe_unused]] bool const called =
            ((count == extents_ + 1 && (body.template operator()<extents_ + 1>(), true)) || ...);
    }(std::make_index_sequence<limit_>());
}

/** A predicate asked as candidates arrive, at most a quad a call, every call at a static extent: a
 *  full quad, or a round's shorter tail. @p item_type_ is a key or a node ID. */
template <typename predicate_type_, typename item_type_>
concept an_immediate_predicate = requires(predicate_type_& predicate, std::span<item_type_ const, quad_lanes_k> items,
                                          std::span<admission_t, quad_lanes_k> admissions) {
    predicate(items, admissions);
};

/** A predicate that pays per call, so it gathers candidates beside the engine's @p payload_type_
 *  and answers them together: a drain hands each admitted payload on and leaves it empty. */
template <typename predicate_type_, typename item_type_, typename payload_type_>
concept an_aggregating_predicate = requires(predicate_type_& predicate, std::span<item_type_ const, quad_lanes_k> items,
                                            std::span<payload_type_ const, quad_lanes_k> payloads) {
    predicate.push(items, payloads);
    predicate.drain([](payload_type_ const&) noexcept {});
};

/** A family handing each executor thread a predicate of its own, as an engine driving its own
 *  threads needs of an aggregating one. */
template <typename predicate_type_>
concept a_per_thread_predicate_family = requires(predicate_type_& predicate, std::size_t thread) {
    { predicate.of_thread(thread) } -> std::same_as<typename predicate_type_::thread_predicate_t&>;
};

/** Asks @p predicate about a quad of @p items, handing @p on_admitted the payload of each it
 *  admits. */
template <typename predicate_type_, typename item_type_, typename payload_type_, std::size_t extent_,
          typename on_admitted_type_>
inline void ask_quad(predicate_type_& predicate, std::span<item_type_ const, extent_> items,
                     std::span<payload_type_ const, extent_> payloads, on_admitted_type_&& on_admitted) noexcept {
    std::array<admission_t, extent_> admissions;
    predicate(items, std::span<admission_t, extent_>(admissions));
    for (std::size_t lane = 0; lane != extent_; ++lane)
        if (admissions[lane] == admission_t::admit_k) on_admitted(payloads[lane]);
}

/** An aggregating @p predicate only gathers the quad, answering it at @ref settle_predicate. */
template <typename predicate_type_, typename item_type_, typename payload_type_, std::size_t extent_,
          typename on_admitted_type_>
    requires an_aggregating_predicate<predicate_type_, item_type_, payload_type_>
inline void ask_quad(predicate_type_& predicate, std::span<item_type_ const, extent_> items,
                     std::span<payload_type_ const, extent_> payloads, on_admitted_type_&&) noexcept {
    predicate.push(items, payloads);
}

/** Ends a round for @p predicate: an immediate one answered every quad already. */
template <typename predicate_type_, typename on_admitted_type_>
inline void settle_predicate(predicate_type_&, on_admitted_type_&&) noexcept {}

/** Answers everything an aggregating @p predicate gathered, handing @p on_admitted each admitted
 *  payload. */
template <typename predicate_type_, typename on_admitted_type_>
    requires requires(predicate_type_& predicate, on_admitted_type_&& on_admitted) { predicate.drain(on_admitted); }
inline void settle_predicate(predicate_type_& predicate, on_admitted_type_&& on_admitted) noexcept {
    predicate.drain(on_admitted);
}

/** Reserves nothing for an immediate @p predicate, which gathers nothing. */
template <typename predicate_type_>
inline status_t reserve_predicate(predicate_type_&, std::size_t) noexcept {
    return status_code_t::success_k;
}

/** Reserves an aggregating @p predicate for @p candidates between two settles, on whatever arena
 *  its engine rewound last. */
template <typename predicate_type_>
    requires requires(predicate_type_& predicate, std::size_t candidates) {
        { predicate.reserve(candidates) } -> std::same_as<status_t>;
    }
inline status_t reserve_predicate(predicate_type_& predicate, std::size_t candidates) noexcept {
    return predicate.reserve(candidates);
}

/** Opens nothing for a predicate every thread shares. */
template <typename predicate_type_, typename executor_type_>
inline status_t open_predicate(predicate_type_&, executor_type_&) noexcept {
    return status_code_t::success_k;
}

/** Opens a per-thread family on @p executor 's scratch, right after the call's rewind. */
template <typename predicate_type_, typename executor_type_>
    requires requires(predicate_type_& predicate, executor_type_& executor) {
        { predicate.open(executor) } -> std::same_as<status_t>;
    }
inline status_t open_predicate(predicate_type_& predicate, executor_type_& executor) noexcept {
    return predicate.open(executor);
}

/** The predicate executor thread @p thread asks: @p predicate itself, which every thread shares. */
template <typename predicate_type_>
inline predicate_type_& thread_predicate(predicate_type_& predicate, std::size_t) noexcept {
    return predicate;
}

/** A family keeping one aggregating predicate per thread hands each thread its own, so an engine
 *  driving its own threads settles each thread's rounds apart. */
template <a_per_thread_predicate_family predicate_type_>
inline typename predicate_type_::thread_predicate_t& thread_predicate(predicate_type_& predicate,
                                                                      std::size_t thread) noexcept {
    return predicate.of_thread(thread);
}

/** Ends a round for @p fold, letting a fold behind an aggregating predicate answer it. */
template <typename fold_type_>
inline void settle_fold(fold_type_&) noexcept {}

template <typename fold_type_>
    requires requires(fold_type_& fold) { fold.settle(); }
inline void settle_fold(fold_type_& fold) noexcept {
    fold.settle();
}

/**
 *  @brief A predicate over keys asked about node IDs: @p key_of_type_ maps a node ID to its key, a
 *      key column or an index's lookup, and the keys go on at the extent the IDs came in.
 *
 *  An aggregating predicate is forwarded the same way, its payloads untouched, so the engines fold
 *  over node IDs alone whichever shape the caller's predicate has.
 */
template <typename predicate_type_, typename key_of_type_>
struct node_predicate {
    predicate_type_& predicate;
    key_of_type_ key_of;

    template <typename node_id_type_, std::size_t extent_,
              typename key_type_ = std::invoke_result_t<key_of_type_ const&, node_id_type_>>
        requires an_immediate_predicate<predicate_type_, key_type_>
    void operator()(std::span<node_id_type_ const, extent_> nodes,
                    std::span<admission_t, extent_> admissions) noexcept {
        std::array<key_type_, extent_> keys;
        for (std::size_t lane = 0; lane != extent_; ++lane) keys[lane] = key_of(nodes[lane]);
        predicate(std::span<key_type_ const, extent_>(keys), admissions);
    }

    template <typename node_id_type_, typename payload_type_, std::size_t extent_,
              typename key_type_ = std::invoke_result_t<key_of_type_ const&, node_id_type_>>
        requires an_aggregating_predicate<predicate_type_, key_type_, payload_type_>
    void push(std::span<node_id_type_ const, extent_> nodes,
              std::span<payload_type_ const, extent_> payloads) noexcept {
        std::array<key_type_, extent_> keys;
        for (std::size_t lane = 0; lane != extent_; ++lane) keys[lane] = key_of(nodes[lane]);
        predicate.push(std::span<key_type_ const, extent_>(keys), payloads);
    }

    template <typename on_admitted_type_>
        requires requires(predicate_type_& predicate, on_admitted_type_&& on_admitted) { predicate.drain(on_admitted); }
    void drain(on_admitted_type_&& on_admitted) noexcept {
        predicate.drain(on_admitted);
    }
};

/** The compiled-out default progress watcher: always continues, so an unwatched long
 *  verb runs to completion with no cancellation checks surviving inlining. */
struct dummy_progress_t {
    template <typename... args_types_>
    static constexpr continuation_t operator()(args_types_&&...) noexcept {
        return continuation_t::continue_k;
    }
};

/** The one-thread executor a SafeGraphs read or write fans out over when its index copies regions
 *  in order: every region runs on the calling thread. */
struct serial_executor_t {
    std::size_t size() const noexcept { return 1; }
    template <typename callback_type_>
    status_t for_tasks(std::size_t tasks, callback_type_&& callback) noexcept {
        for (std::size_t task = 0; task != tasks; ++task) callback(task, 0, 0);
        return status_code_t::success_k;
    }
};

/** The GPU vendors USearch drives, each through a runtime loaded on first use, so one binary
 *  addresses every vendor's cards at once and loads where none is installed. */
enum class gpu_vendor_t : u32_t {
    unknown_k = 0,

    /** NVIDIA, through the static CUDA runtime and driver entry points it resolves. */
    nvidia_k,

    /** AMD, through the HIP runtime opened at first use and embedded code objects. */
    amd_k,

    /** Apple, through Metal and kernels compiled from embedded source at first use. */
    apple_k,
};

/** One GPU as its vendor's driver reports it - the vendor, that vendor's own ordinal and its raw
 *  architecture - with what a banner or a benchmark row reports, so no harness calls a vendor SDK;
 *  the C layer picks a class by whether the driver loads its unit there. */
struct gpu_device_t {
    gpu_vendor_t vendor = gpu_vendor_t::unknown_k;
    u32_t vendor_ordinal = 0;

    /** The CUDA compute capability, the AMD @c gfx version or the newest Apple GPU family, major
     *  then minor. */
    u32_t architecture_major = 0;
    u32_t architecture_minor = 0;

    /** Lanes of one warp, wavefront or simdgroup, as the driver reports it; zero where only a built
     *  pipeline reports it. */
    u32_t warp_lanes = 0;

    /** Streaming multiprocessors, compute units or GPU cores. */
    u32_t compute_units = 0;

    /** Device memory, or the working set Metal recommends for unified memory. */
    u64_t memory_bytes = 0;

    /** The vendor's own name for the device, NUL-terminated and truncated to fit. */
    char name[64] = {};
};

/** Reads the vendor and its ordinal from a @p name like @c cuda:0 , @c rocm:0 or @c metal:0 into
 *  @p device , or fails with @c invalid_argument_k, and with @c device_k for an ordinal past what
 *  any vendor's own numbering can reach. */
inline status_t read_device_name(std::string_view name, gpu_device_t& device) noexcept {
    struct runtime_t {
        std::string_view prefix;
        gpu_vendor_t vendor;
    };
    runtime_t const runtimes[] = {
        {"cuda:", gpu_vendor_t::nvidia_k},
        {"rocm:", gpu_vendor_t::amd_k},
        {"metal:", gpu_vendor_t::apple_k},
    };
    for (auto const& [prefix, vendor] : runtimes) {
        if (!name.starts_with(prefix)) continue;
        char const *const digits = name.data() + prefix.size(), *const end = name.data() + name.size();
        std::from_chars_result const read = std::from_chars(digits, end, device.vendor_ordinal);
        if (digits == end || read.ptr != end) return status_code_t::invalid_argument_k;
        device.vendor = vendor;
        return read.ec == std::errc {} ? status_code_t::success_k : status_code_t::device_k;
    }
    return status_code_t::invalid_argument_k;
}

/** Devices one vendor's listing holds at most, so the process-wide listing needs no heap. */
inline constexpr std::size_t gpu_devices_capacity_k = 64;

/** The kernels the process loaded with one vendor's @p module_type_ on every device of that
 *  vendor, which each vendor's device header specializes and the GPU runtime holds. */
template <typename module_type_>
struct kernel_tables;

/** The rung a build leaves out: no capability, so @ref highest_kit passes over it, and every ladder
 *  stays one list rather than a run of preprocessor branches. */
struct uncompiled_kit_t {
    static constexpr unsigned capability_k = 0;
};

/**
 *  @brief Picks the first of @p kits_ that @p caps_ runs, else @p floor_ - a ladder's one closing
 *      @c >::type, with no nested @c std::conditional_t pile.
 *
 *  Every kit states @c capability_k, the capability it runs under. A kit whose target this build
 *  cannot hold is @ref uncompiled_kit_t, so naming it in a ladder never needs its body. @p caps_ is
 *  a NumKong or a StringZilla capability set, whichever the kits state theirs in.
 */
template <auto caps_, typename floor_, typename... kits_>
struct highest_kit {
    using type = floor_;
};

template <auto caps_, typename floor_, typename head_, typename... tail_>
struct highest_kit<caps_, floor_, head_, tail_...> {
    using type = std::conditional_t<(caps_ & head_::capability_k) != 0, head_,
                                    typename highest_kit<caps_, floor_, tail_...>::type>;
};

/**
 *  @brief The high half of the full @p first x @p second product - the multiply-shift
 *      kernel mapping a uniform word onto a bounded range without division.
 *
 *  Computed in half-width limbs, so no double-width type is ever needed: one definition
 *  serves every unsigned width on every compiler, @c constexpr and device-callable alike.
 *  Schoolbook four-limb form from Henry S. Warren Jr., "Hacker's Delight", 2nd ed., §8-2.
 */
template <typename word_type_>
constexpr word_type_ multiply_high(word_type_ first, word_type_ second) noexcept {
    static_assert(std::is_integral_v<word_type_> && std::is_unsigned_v<word_type_>,
                  "The limb split relies on unsigned wrap-around");
    constexpr unsigned half_bits_k = sizeof(word_type_) * 4u;
    constexpr word_type_ half_mask_k = (word_type_(1) << half_bits_k) - word_type_(1);
    word_type_ const first_low = first & half_mask_k, first_high = first >> half_bits_k;
    word_type_ const second_low = second & half_mask_k, second_high = second >> half_bits_k;
    word_type_ const cross = (first_low * second_low >> half_bits_k) + first_high * second_low;
    word_type_ const cross_with_carry = (cross & half_mask_k) + first_low * second_high;
    return first_high * second_high + (cross >> half_bits_k) + (cross_with_carry >> half_bits_k);
}

/** 2^64 and 2^32 divided by the golden ratio, rounded to odd: SplitMix64's step and Fibonacci
 *  hashing's multipliers, each a bijection that spreads consecutive integers apart. */
inline constexpr u64_t golden_ratio_u64_k = 0x9E3779B97F4A7C15ull;
inline constexpr u32_t golden_ratio_u32_k = 0x9E3779B9u;

/** Avalanches all 64 bits of @p word - the SplitMix64 finalizer, the one bit-mixing
 *  primitive behind the PRNG, the UUID hash, and the open-addressing probe starts. */
constexpr u64_t mix_bits(u64_t word) noexcept {
    word = (word ^ (word >> 30)) * 0xBF58476D1CE4E5B9ull;
    word = (word ^ (word >> 27)) * 0x94D049BB133111EBull;
    return word ^ (word >> 31);
}

/** The seed of a round's draws from the health check @p measured before them, so a restitch of a
 *  changed graph draws anew while the ID order decides nothing. */
constexpr u64_t round_seed(reachability_t const& measured) noexcept {
    return mix_bits(measured.audited_nodes ^
                    mix_bits(measured.reachable_nodes ^
                             mix_bits(measured.unlinked ^ mix_bits(measured.underlinked ^ measured.depth_from_root))));
}

/** How far @p candidate sits past @p query on the Fibonacci-hashed ring, the hashes' difference
 *  modulo 2^32. Equal distances order by it, so each member of a duplicate class prefers its own
 *  successor on the ring, never the class's lowest ID. */
constexpr u32_t ring_offset(u32_t candidate, u32_t query) noexcept { return golden_ratio_u32_k * (candidate - query); }

/** The image of @p position under a bijection over <tt>[0, count)</tt> keyed by @p seed: two odd
 *  multiplies around an xor-shift over the next power of two, its cycle walked until the image
 *  falls below @p count, so the first few positions name distinct nodes in constant expected time,
 *  never a scan. Positions at or past @p count have no image. */
constexpr u64_t seeded_bijection(u64_t position, u64_t count, u64_t seed) noexcept {
    if (count < 2) return 0;
    std::size_t const bits = static_cast<std::size_t>(std::bit_width(count - 1));
    u64_t const mask = bits == 64 ? ~u64_t {0} : (u64_t {1} << bits) - 1;
    u64_t const first_multiplier = mix_bits(seed) | 1u, second_multiplier = mix_bits(seed + 1) | 1u;
    u64_t const offset = mix_bits(seed + 2);
    u64_t image = position;
    do {
        image = (image * first_multiplier + offset) & mask;
        image ^= image >> (bits / 2 + 1);
        image = (image * second_multiplier) & mask;
    } while (image >= count);
    return image;
}

/**
 *  @brief Minimal 8-byte SplitMix64 engine for stochastic NSW start-point selection - the
 *      cheap-to-construct sibling of the standard engines, paired with @ref uniform_below
 *      the way the standard pairs engines with distributions.
 *
 *  Picked over @c std::mt19937 (5 KB of per-thread state on libstdc++) and @c std::minstd_rand
 *  (a per-call 64-bit modulo). Quality is ample for spreading entry points; each traversal
 *  context owns one, seeded distinctly per thread or warp lane so the streams decorrelate.
 *  Every member is @c constexpr, so CUDA toolchains compiling with relaxed-constexpr call
 *  it from device code through this one definition. Satisfies the standard
 *  @c uniform_random_bit_generator concept, so the standard distributions accept it too.
 */
struct splitmix64_t {
    using result_type = u64_t;

    u64_t state = 0;

    static constexpr u64_t(min)() noexcept { return 0; }
    static constexpr u64_t(max)() noexcept { return ~u64_t(0); }

    /** One SplitMix64 step: 64 fresh uniform bits. */
    constexpr u64_t operator()() noexcept { return mix_bits(state += golden_ratio_u64_k); }
};

/** A SplitMix64 stream for @p key, decorrelated from the streams of its neighboring keys. */
constexpr splitmix64_t seeded_stream(u64_t key) noexcept { return splitmix64_t {mix_bits(key)}; }

/**
 *  @brief Uniform index distribution over [0, @c bound) - the cheap sibling of
 *      @c std::uniform_int_distribution: an aggregate holding one word, drawing through a single
 *      width-appropriate multiply-shift, no rejection loop.
 *
 *  Bias is about @c bound / 2^w for the index's bit width w, negligible for entry-point selection.
 *
 *  The random operand narrows to the index width @b before the multiply: wider surviving
 *  engine bits would fall in the kept half and escape the bound.
 */
template <typename index_type_>
struct uniform_below;

template <>
struct uniform_below<u32_t> {
    u32_t bound = 0;

    /** One draw, through plain 64-bit arithmetic. */
    template <typename generator_type_>
    constexpr u32_t operator()(generator_type_& generator) const noexcept {
        return static_cast<u32_t>(static_cast<u64_t>(static_cast<u32_t>(generator())) * bound >> 32u);
    }
};

template <>
struct uniform_below<u64_t> {
    u64_t bound = 0;

    /** One draw, through the high half of the 128-bit product. @ref multiply_high */
    template <typename generator_type_>
    constexpr u64_t operator()(generator_type_& generator) const noexcept {
        return multiply_high(static_cast<u64_t>(generator()), bound);
    }
};

/** The sentinel an engine of @p node_id_type_ IDs writes where a neighbor slot holds none: the
 *  all-ones pattern, never a valid node ID within a sub-index, doubling as the lock word of every
 *  neighbor list it guards. */
template <typename node_id_type_>
struct node_id_limits {
    static constexpr node_id_type_ unknown_k = (std::numeric_limits<node_id_type_>::max)();
};

/** Distance representation shared by all metrics, regardless of the stored dtype. */
using distance_t = f32_t;

/** The radius of a round that wants every distance exact: nothing is ever too far, not even a
 *  distance that overflowed to infinity. It is @c constexpr, so the CUDA and HIP toolchains,
 *  relaxed-constexpr, call it from device code through this one definition. */
template <typename distance_type_>
constexpr distance_type_ unbounded_radius() noexcept {
    if constexpr (std::numeric_limits<distance_type_>::has_infinity)
        return std::numeric_limits<distance_type_>::infinity();
    else return (std::numeric_limits<distance_type_>::max)();
}

/** One traversal candidate as the device result buffers hold it: a 32-bit node ID paired with its
 *  distance to the query. */
struct scored_node_t {
    /** Identifier of the scored node within its sub-index. */
    u32_t node_id;

    /** Distance to the query, in the instantiated kernel's metric. */
    distance_t distance;

    /** The last entry a ranking that breaks ties by node ID can hold at @p distance: a frontier
     *  shedding below it keeps every tie at that distance. */
    static constexpr scored_node_t furthest_at(distance_t distance) noexcept {
        return {(std::numeric_limits<u32_t>::max)(), distance};
    }
};

/** One entry as a sharded index names it: the shard holding it, positional in placement order, and
 *  its node ID inside that shard's own space. */
template <typename node_id_type_>
struct alignas(sizeof(u64_t)) shard_node {
    u32_t shard = 0;
    node_id_type_ node = 0;

    friend constexpr std::strong_ordering operator<=>(shard_node const&, shard_node const&) noexcept = default;
};

/** Warps per thread block of every kernel of the VRAM design but a block of one walker, whose width
 *  the host picks - four schedulers per multiprocessor on every modern GPU, one lane group each. */
inline constexpr u32_t vram_warps_per_block_k = 4;

/** Ceiling on concurrently in-flight candidate gathers per lane - the memory-parallelism window
 *  over the @b candidate axis; the NVIDIA index also caps the lanes sharing one row at it, so a
 *  wide row takes more steps rather than more reductions. */
inline constexpr u32_t vram_max_gathers_in_flight_k = 8;

/** IDs the first insert wave over an empty shard admits at once, a measured width: every GPU design
 *  ramps its waves up from it. */
inline constexpr u32_t vram_admission_ramp_floor_k = 32;

/** Share of the nodes already below it a basic insert wave admits, as a negative power of two,
 *  measured: a quarter of them, the widest at which re-selected waves still reach the recall of
 *  entries inserted one at a time, since a basic wave's nodes link one another only through the
 *  walk after the merge. */
inline constexpr u32_t vram_basic_admission_share_log2_k = 2;

/** The end of the insert wave admitting from @p wave_first, its share @p share_log2 of the nodes
 *  below it and never under @c vram_admission_ramp_floor_k, short of @p end_id. */
constexpr u64_t vram_admission_wave_end(u64_t wave_first, u64_t end_id, u32_t share_log2) noexcept {
    return min_of(end_id, wave_first + max_of(wave_first >> share_log2, u64_t {vram_admission_ramp_floor_k}));
}

/** Slots of the widest register rung on the walks' rung ladder,
 *  @c vram_sorted_candidates<16,warp_t>: as many ranks per lane. A walk expanding past that rung's
 *  width - this times the warp's lanes, 512 on 32-lane warps - takes the arena frontier instead, so
 *  no expansion or count is capped by it. */
inline constexpr u32_t vram_widest_candidate_slots_k = 16;

/** Query-head groups an attend walk ranks memory keys for, on every device. An attend walks the
 *  query heads of one token over a graph of memory keys, and query head @b h belongs to group
 *  @b h mod this count, so up to this many heads rank alone and past it a group holds several.
 *  Each group keeps the keys nearest to it, at one less the best dot among its heads, and the
 *  groups take turns choosing the next key to expand over one visited set, so a region only one
 *  head points at is explored as surely as the one the largest dots point at. */
inline constexpr u32_t attend_head_groups_k = 8;

/** Keys each of @p head_groups_ query-head groups keeps at breadth @p expansion. */
template <u32_t head_groups_ = attend_head_groups_k>
constexpr std::size_t attend_group_breadth(std::size_t expansion) noexcept {
    static_assert(head_groups_ > 0, "The breadth is shared out among the groups, so at least one must exist");
    return divide_round_up<std::size_t>(expansion, head_groups_);
}

/** Query-head groups a token of @p heads_count query heads ranks for. */
template <u32_t head_groups_ = attend_head_groups_k>
constexpr std::size_t attend_groups_count(std::size_t heads_count) noexcept {
    static_assert(head_groups_ > 0, "A token with query heads needs at least one group to rank its keys");
    return min_of<std::size_t>(heads_count, head_groups_);
}

/** Keeps the larger dot, ignoring NaNs whenever a head supplies a number. */
template <typename dot_type_>
constexpr dot_type_ attend_best_dot(dot_type_ best, dot_type_ candidate) noexcept {
    return best != best || candidate > best ? candidate : best;
}

/** The distance at which query-head group @p group ranks the key in lane @p lane of @p dots,
 *  @b [heads,lanes], ignoring NaNs when another head supplies a numerical dot. */
template <u32_t head_groups_ = attend_head_groups_k, typename dots_type_>
distance_t attend_group_distance(dots_type_ const& dots, std::size_t group, std::size_t lane) noexcept {
    static_assert(head_groups_ > 0, "A group's heads stride by the group count, so a zero count never ends");
    distance_t best = static_cast<distance_t>(dots[group, lane]);
    for (std::size_t member = group + head_groups_; member < dots.extent(0); member += head_groups_)
        best = attend_best_dot(best, static_cast<distance_t>(dots[member, lane]));
    return 1 - best;
}

/** Largest physical slab a VRAM column maps, rounded to the driver's granularity at reservation;
 *  smaller ones double up to it, so a sparse shard maps a single granularity where a column would
 *  otherwise take a whole slab. */
inline constexpr std::size_t preferred_slab_bytes_k = 128u << 20;

/** Telemetry slots a device's first pin holds, more than the shards one device usually serves;
 *  past them the run pins twice as many. */
inline constexpr std::size_t slots_per_pin_k = 64;

/** Device-resident telemetry counters, one block per driving context, zeroed at each submission
 *  and read after its drain. */
struct vram_telemetry_block_t {
    u64_t hops, scored, lock_attempts, lock_skips, reselections, restarts, locked_drops;

    /** Scored candidates split by storage residency; zero unless the view names a resident
     *  range. */
    u64_t local_scored, remote_scored;

    /** Frontier tails compacted to what can still rank, entries tied at that radius a compacted
     *  tail still could not fit, and visited-set claims out of probes, which re-scored. */
    u64_t tail_compactions, tail_dropped, visited_saturations;

    /** Re-selected nodes whose neighbor set gained a member it lacked; order never counts. */
    u64_t changed_nodes;

    /** Distances a search's seeding walks scored by sketch, apart from @c scored. */
    u64_t sketched;
};

/** The bit of every claim word one thread sets to change the storage; the bits below it count
 *  entries. Setting it twice changes nothing, so losers leave the word as it was. */
inline constexpr unsigned claim_held_bit_k = 63;
inline constexpr u64_t claim_held_k = u64_t {1} << claim_held_bit_k;

/**
 *  @brief The claim word of an index in RAM: its free entries under the held bit, where many claims
 *      run at once, and one short of entries grows the storage or sleeps until its peer has.
 *
 *  The count sits 2^62 above zero, so claims waiting for entries never borrow from the bit: 2^30
 *  threads may claim 2^32 entries each. Its callers keep each claim within their own ceiling.
 *
 *  @tparam wait_bound_types_ The tag of an uncapped sleep, as the holder's release always wakes it;
 *      none takes the waiter's default.
 */
template <typename wait_type_, template <typename> class atomic_ref_template_, typename... wait_bound_types_>
struct free_entries {
    template <typename word_type_>
    using atomic_ref = atomic_ref_template_<word_type_>;

    /** The count of an index with no free entries. */
    static constexpr u64_t none_k = u64_t {1} << 62;

    /** Never assign to it: only add, subtract and set the bit. */
    u64_t word = none_k;

    /** Entries free, less the claims in flight; negative while those claims lack some. */
    i64_t count() const noexcept { return count_in_(atomic_ref<u64_t const>(word).load(std::memory_order_acquire)); }

    /**
     *  @brief Takes @p entries, growing the storage when too few are free.
     *
     *  @param[in] grow Adds storage for at least the entries it is given, and answers how many it
     *      added and its status; only the thread holding the bit runs it.
     *  @param[in] lacks Whether the storage has no place for the entries it is given, whatever the
     *      claims in flight do.
     *  @return The status of @p grow, unless entries other claims gave back suffice.
     */
    template <typename grow_type_, typename lacks_type_>
    status_t claim(std::size_t entries, grow_type_&& grow, lacks_type_&& lacks) noexcept {
        atomic_ref<u64_t> const claims {word};
        i64_t const claimed = static_cast<i64_t>(entries);
        while (count_in_(claims.fetch_sub(entries, std::memory_order_acquire)) < claimed) {
            if (!claims.fetch_test_and_set_bit(claim_held_bit_k, std::memory_order_acquire))
                return grow_and_claim_(claimed, grow, lacks);
            claims.store_add(entries, std::memory_order_release);
            wait_out_holder_();
        }
        return status_code_t::success_k;
    }

    /** Takes @p entries the caller knows are free. */
    void take(std::size_t entries) noexcept { atomic_ref<u64_t>(word).store_sub(entries, std::memory_order_relaxed); }

    /** Gives back @p entries, also beside a growth. */
    void give_back(std::size_t entries) noexcept {
        atomic_ref<u64_t>(word).store_add(entries, std::memory_order_release);
    }

    /** Sleeps until no thread holds the storage, then holds it; claims that fit go on. */
    void hold() noexcept {
        while (atomic_ref<u64_t>(word).fetch_test_and_set_bit(claim_held_bit_k, std::memory_order_acquire))
            wait_out_holder_();
    }

    /** Ends the hold, adding the @p entries the storage gained. */
    void release(std::size_t entries) noexcept {
        atomic_ref<u64_t>(word).store_sub(claim_held_k - entries, std::memory_order_release);
    }

  private:
    static i64_t count_in_(u64_t observed) noexcept { return static_cast<i64_t>((observed & ~claim_held_k) - none_k); }

    /** Ends @ref claim for the thread that set the bit. */
    template <typename grow_type_, typename lacks_type_>
    status_t grow_and_claim_(i64_t claimed, grow_type_& grow, lacks_type_& lacks) noexcept {
        // The count lacks the entries of peers in flight too, but this claim lacks its own at most.
        std::size_t const lacking = static_cast<std::size_t>(min_of(max_of(-count(), i64_t {0}), claimed));
        auto [added, status] = grow(lacking);
        // A refusal stands only once the peers in flight settle.
        while (failed(status)) {
            u64_t const observed = atomic_ref<u64_t>(word).load(std::memory_order_acquire);
            if (count_in_(observed) + static_cast<i64_t>(added) >= 0) status = status_code_t::success_k;
            else if (lacks(static_cast<std::size_t>(claimed))) break;
            else wait_type_ {}(&word, observed, 0u);
        }
        release(added + (failed(status) ? static_cast<std::size_t>(claimed) : 0));
        return status;
    }

    void wait_out_holder_() const noexcept {
        atomic_ref<u64_t const> const claims {word};
        for (u64_t observed = claims.load(std::memory_order_relaxed); observed & claim_held_k;
             observed = claims.load(std::memory_order_relaxed))
            wait_type_ {}(&word, observed, 0u, wait_bound_types_ {}...);
    }
};

/**
 *  @brief The claim word of an index on a GPU: the entries claimed under the held bit, where one
 *      batch, load, reserve or plan runs at a time, and any other is refused rather than waits.
 *
 *  A batch adds its entries to the count and holds the word until they are visible. A caller that
 *  closes the word leaves the count at the watermark, the entries every reader sees, which these
 *  calls take as @p visible.
 */
struct claim_word_t {
    u64_t word = 0;

    /** Whether a caller holds the word with no batch or load in flight. */
    bool closed(std::size_t visible) const noexcept {
        u64_t const observed = standard_atomic_ref<u64_t const>(word).load(std::memory_order_acquire);
        return observed >= claim_held_k && (observed & ~claim_held_k) <= visible;
    }

    /** Entries claimed by batches and loads, visible or not. */
    std::size_t claimed(std::size_t visible) const noexcept {
        u64_t const observed = standard_atomic_ref<u64_t const>(word).load(std::memory_order_acquire);
        return max_of<std::size_t>(observed & ~claim_held_k, visible);
    }

    /**
     *  @brief Holds the word and claims the next @p entries, so the caller alone grows, launches
     *      and publishes them; answers the first.
     *
     *  @par Statuses:
     *  - @c contended_k Another call holds the word.
     *  - @c overflow_k The entries pass @p max_entries.
     */
    expected<std::size_t> claim(std::size_t entries, std::size_t max_entries) noexcept {
        if (status_t const held = close(); failed(held)) return {{}, held};
        standard_atomic_ref<u64_t> const claims {word};
        std::size_t const first = claims.load(std::memory_order_relaxed) & ~claim_held_k;
        if (entries > max_entries - first) {
            claims.store_sub(claim_held_k, std::memory_order_release);
            return {{}, status_code_t::overflow_k};
        }
        claims.store_add(entries, std::memory_order_relaxed);
        return {first, status_code_t::success_k};
    }

    /** Ends a claim whose entries are visible. */
    void release() noexcept { standard_atomic_ref<u64_t>(word).store_sub(claim_held_k, std::memory_order_release); }

    /** Ends a claim over @p entries that launched nothing, giving them back. */
    void unclaim(std::size_t entries) noexcept {
        standard_atomic_ref<u64_t>(word).store_sub(claim_held_k + entries, std::memory_order_release);
    }

    /**
     *  @brief Holds the word, so every other call refuses until @ref reopen.
     *
     *  @par Statuses:
     *  - @c contended_k Another call holds the word.
     */
    status_t close() noexcept {
        if (standard_atomic_ref<u64_t>(word).fetch_test_and_set_bit(claim_held_bit_k, std::memory_order_acquire))
            return {status_code_t::contended_k, "Another call holds the claim word"};
        return status_code_t::success_k;
    }

    /** Drops the count of a held word to zero, with the watermark. */
    void forget() noexcept { standard_atomic_ref<u64_t>(word).store(claim_held_k, std::memory_order_relaxed); }

    /** Ends a hold at @p visible, past every entry a load published meanwhile. */
    void reopen(std::size_t visible) noexcept {
        standard_atomic_ref<u64_t>(word).store(visible, std::memory_order_release);
    }
};

/** Who holds the claim word through a load: the plan, whose end releases it, or its caller, who
 *  closed it around the load. */
enum class claim_holder_t : u8_t { plan_k, caller_k };

#pragma region Gates

/**
 *  @brief Shared among mutators, try-unique for stop-the-world, wait-free to probe - one
 *      plain 64-bit word, so every reading is a consistent joint snapshot.
 *
 *  The word packs forty-one generation bits on top, a dedicated unique bit, and twenty-two
 *  holder bits - the OS pid ceiling bounds simultaneous holders well below that. The
 *  generation steps on every shared @b and unique acquisition: a whole acquisition that
 *  opens and closes between two probes still moves it, and wrapping it inside one probe
 *  bracket would need days of saturated acquisitions. With the generation on top its carry
 *  leaves the word, so the shared side is one blind add of a holder and a step, backed off
 *  when the unique bit was already set; only the unique side compare-exchanges, from a
 *  free word.
 */
template <typename wait_type_ = dummy_waiter_t, template <typename> class atomic_ref_template_ = standard_atomic_ref>
struct shared_mutex {
    template <typename word_type_>
    using atomic_ref = atomic_ref_template_<word_type_>;

    u64_t word {0};

    /** Bits counting holders: Linux's @c PID_MAX_LIMIT, 2^22, bounds the threads alive at once. */
    inline static constexpr std::size_t holder_bits_k = 22;

    inline static constexpr u64_t holders_mask_k = (u64_t {1} << holder_bits_k) - 1;
    inline static constexpr u64_t unique_bit_k = u64_t {1} << holder_bits_k;
    inline static constexpr u64_t generation_unit_k = unique_bit_k << 1;
    inline static constexpr u64_t generation_mask_k = ~(generation_unit_k - 1);

    /** One consistent reading: how the gate is held & how often it has been. */
    struct snapshot_t {
        u64_t generation = 0;
        std::size_t holders = 0;
        bool unique = false;

        bool unlocked() const noexcept { return !holders && !unique; }
    };

    /** Enters the shared side, waiting out a unique holder through the waiter. */
    void lock_shared() noexcept {
        annotate_lock_shared_started(&word);
        // A masked compare-exchange kept the fields apart while the generation sat under the
        // unique bit; it retried under contention where this one add does not.
        while (true) {
            u64_t const observed = atomic_ref<u64_t>(word).fetch_add(generation_unit_k + 1, std::memory_order_acquire);
            if (!(observed & unique_bit_k)) break;
            // Joined behind a unique holder: hand the holder back, then wait for the word to move.
            u64_t const backed_off = atomic_ref<u64_t>(word).fetch_sub(1, std::memory_order_release) - 1;
            wait_type_ {}(&word, backed_off, 0u);
        }
        // Pairs with the acquire fence before a certified probe's exit snapshot: a neighbor list
        // read that returned a store made under this hold proves the acquisition to that snapshot,
        // which can then no longer read the word from before it. Arm and POWER need the fence as
        // much as the C++ model does: an acquire orders the add's read before the neighbor list
        // stores, not its write.
        std::atomic_thread_fence(std::memory_order_release);
        annotate_lock_shared_acquired(&word);
    }

    void unlock_shared() noexcept {
        // The raw release precedes the bracket: inside it TSan ignores the word's own
        // atomics, and the certified probes' acquire would otherwise pair with nothing.
        annotate_release(&word);
        annotate_unlock_shared_started(&word);
        atomic_ref<u64_t>(word).store_sub(u64_t {1}, std::memory_order_release);
        annotate_unlock_shared_finished(&word);
    }

    /** Takes the unique side only from a genuinely free word - generation churn
     *  retries, it is not contention - and never waits: a refusal is the answer. */
    [[nodiscard]] bool try_lock() noexcept {
        annotate_try_lock_started(&word);
        u64_t observed = atomic_ref<u64_t>(word).load(std::memory_order_relaxed);
        while ((observed & (holders_mask_k | unique_bit_k)) == 0)
            if (atomic_ref<u64_t>(word).compare_exchange_weak(observed, (observed + generation_unit_k) | unique_bit_k,
                                                              std::memory_order_acquire, std::memory_order_relaxed)) {
                annotate_try_lock_acquired(&word);
                return true;
            }
        annotate_try_lock_refused(&word);
        return false;
    }

    void unlock() noexcept {
        annotate_release(&word);
        annotate_unlock_started(&word);
        atomic_ref<u64_t>(word).clear_bits(unique_bit_k, std::memory_order_release);
        annotate_unlock_finished(&word);
    }

    /** The wait-free probe the certified readers bracket their walks with. */
    snapshot_t snapshot() noexcept {
        u64_t const observed = atomic_ref<u64_t const>(word).load(std::memory_order_acquire);
        annotate_acquire(&word);
        return {observed & generation_mask_k, static_cast<std::size_t>(observed & holders_mask_k),
                (observed & unique_bit_k) != 0};
    }
};

#pragma endregion Gates

/** Shards viewed as one, defined in <tt>usearch/utilities/ram_shards.hpp</tt>; declared here, so a
 *  shard type including nothing past this header can still befriend the set that closes its
 *  claims. */
template <typename index_type_, template <typename> class atomic_ref_template_, typename wait_type_,
          typename allocator_type_>
struct shard_set;

} // namespace unum::usearch::utilities

namespace unum::usearch {
namespace util = utilities;
} // namespace unum::usearch

/** Makes @c uuid128_t a first-class key of standard-hash-keyed containers: fold one mixed
 *  half into the other, then mix again - @ref unum::usearch::utilities::mix_bits twice. */
template <>
struct std::hash<unum::usearch::utilities::uuid128_t> {
    static std::size_t operator()(unum::usearch::utilities::uuid128_t const& key) noexcept {
        namespace util = unum::usearch::utilities;
        struct halves_t {
            util::u64_t low, high;
        };
        auto const halves = std::bit_cast<halves_t>(key);
        return static_cast<std::size_t>(util::mix_bits(halves.low ^ util::mix_bits(halves.high)));
    }
};
