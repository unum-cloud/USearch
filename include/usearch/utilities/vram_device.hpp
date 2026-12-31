/**
 *  @file include/usearch/utilities/vram_device.hpp
 *  @author Ash Vardanian
 *  @date July 22, 2026
 *  @brief The vendor-neutral face of the GPU residency: every vendor's driver, the device listing,
 *      one executor and one arena over every vendor.
 *
 *  One binary drives NVIDIA, AMD and Apple GPUs at once, each vendor through a runtime its caller
 *  loads once and declared without its SDK, so every unit names all three: NVIDIA devices are
 *  listed first, then AMD, then Apple. A vendor whose runtime is absent contributes no devices.
 *
 *  Every vendor's device header provides the same surface: a vendor-prefixed listing into a
 *  caller's buffer, an executor with a static @c spawn over its driver and vendor ordinals whose
 *  streams satisfy @c a_gpu_stream, and a device arena on the device of the executor's first
 *  stream, with @c allocate, @c contains, @c clear and @c release, beside a page-locked one for
 *  outputs in RAM where the vendor keeps device memory apart. The driver tables, the stream
 *  owners, the executors, the concepts and the spawn below sit in the Shared VRAM regions, which
 *  every sibling engine also has, and @c selftest @c --siblings lists where they differ.
 */
#pragma once

#include <cstddef> // `std::size_t` - byte counts & ordinals
#include <cstdint> // `std::uintptr_t` - a stream's addresses
#include <cstdio>  // `std::snprintf` - a kernel symbol's digits
#include <cstring> // `std::strlen` - a name's length prefix in a kernel symbol

#include <bit>         // `std::bit_floor` - a checkpoint batch's rows
#include <concepts>    // `std::same_as`, `std::convertible_to` - the stream and executor concepts
#include <span>        // `std::span` - the listing written
#include <type_traits> // `std::is_enum_v`, `std::is_same_v` - a kernel symbol's arguments
#include <utility>     // `std::to_underlying` - a kernel symbol's enum arguments
#include <variant>     // `std::variant`, `std::monostate` - one alternative per vendor

#include <numkong/types.h> // `nk_dtype_t` - a kernel symbol's dtype argument

#include "usearch/utilities/ram_buffers.hpp"        // `growing_arena` - page-locked chunks
#include "usearch/utilities/types.hpp"              // `gpu_device_t` - one listed GPU
#include "usearch/utilities/vram_amd_device.hpp"    // `hip_executor_t`, `hip_device_arena_t` - the AMD alternatives
#include "usearch/utilities/vram_apple_device.hpp"  // `metal_executor_t`, `metal_unified_arena_t` - Apple's
#include "usearch/utilities/vram_nvidia_device.hpp" // `cuda_executor_t`, `cuda_device_arena_t` - NVIDIA's

namespace unum::usearch::utilities {

/** USearch's optional driver entries beyond the shared tables: virtual memory, the Tensor Memory
 *  Accelerator's encoder and cuFile on NVIDIA, and virtual memory on AMD; each resolves apart, so
 *  a missing one never empties the shared tables. */
struct gpu_driver_extensions_t {
    cuda_extensions_t cuda;
    hip_extensions_t hip;

    gpu_driver_extensions_t() noexcept : cuda(cuda_extensions_t::load()), hip(hip_extensions_t::load()) {}
};

#pragma region Shared VRAM

/** Every vendor's driver table, Apple's device contexts and the engine's optional entries, which a
 *  caller builds once per process and hands to every GPU call; a vendor whose runtime is absent
 *  keeps an empty table. */
struct gpu_drivers_t {
    cuda_api_t cuda;
    hip_api_t hip;
    metal_api_t metal;
    metal_contexts_t metal_contexts;

    /** The engine's optional entries, resolved apart from the tables above. */
    gpu_driver_extensions_t extensions;

    gpu_drivers_t() noexcept
        : cuda(cuda_api_t::load()), hip(hip_api_t::load()), metal(metal_api_t::load()), metal_contexts(metal) {}
    gpu_drivers_t(gpu_drivers_t const&) = delete;
    gpu_drivers_t& operator=(gpu_drivers_t const&) = delete;
};

/** The driver each vendor's executor spawns over: its runtime's table, or Apple's contexts. */
inline cuda_api_t& driver_of(gpu_drivers_t& drivers, std::type_identity<cuda_executor_t>) noexcept {
    return drivers.cuda;
}
inline hip_api_t const& driver_of(gpu_drivers_t& drivers, std::type_identity<hip_executor_t>) noexcept {
    return drivers.hip;
}
inline metal_contexts_t& driver_of(gpu_drivers_t& drivers, std::type_identity<metal_executor_t>) noexcept {
    return drivers.metal_contexts;
}

/** What a calling thread has current in the runtime of @p executor_type_ , which is current again
 *  once this dies; Metal and the host select no device. */
template <typename executor_type_>
using caller_t = std::conditional_t<
    std::is_same_v<executor_type_, cuda_executor_t>, cuda_caller_context_t,
    std::conditional_t<std::is_same_v<executor_type_, hip_executor_t>, hip_caller_device_t, std::monostate>>;

/** The @ref caller_t of one vendor's executor; no other runtime is asked, as restoring a HIP device
 *  opens it. */
inline cuda_caller_context_t caller_of(gpu_drivers_t const& drivers, std::type_identity<cuda_executor_t>) noexcept {
    return cuda_caller_context_t {drivers.cuda};
}
inline hip_caller_device_t caller_of(gpu_drivers_t const& drivers, std::type_identity<hip_executor_t>) noexcept {
    return hip_caller_device_t {drivers.hip};
}
inline std::monostate caller_of(gpu_drivers_t const&, std::type_identity<metal_executor_t>) noexcept { return {}; }

/** Writes into @p into every device @p drivers reach, NVIDIA first, then AMD, then Apple, as each
 *  driver reports it, and answers how many it wrote. */
inline std::size_t list_gpu_devices(gpu_drivers_t const& drivers, std::span<gpu_device_t> into) noexcept {
    std::size_t count = list_nvidia_gpu_devices(drivers.cuda, into);
    count += list_amd_gpu_devices(drivers.hip, into.subspan(count));
    count += list_apple_gpu_devices(drivers.metal_contexts, into.subspan(count));
    return count;
}

/** What one vendor's stream answers: its device, binding it, waiting for everything queued, and
 *  the memory operations queued in its order, each with that device bound. */
template <typename stream_type_>
concept a_gpu_stream = requires(stream_type_& stream, stream_type_ const& spawned, std::size_t bytes,
                                std::uintptr_t address, bytes_span_t target) {
    { spawned.ordinal } -> std::convertible_to<std::size_t>;
    { spawned.bind() } -> std::same_as<status_t>;
    { stream.wait() } -> std::same_as<status_t>;
    { stream.allocate_async(bytes) } -> std::same_as<expected<std::uintptr_t>>;
    { stream.free_async(address) };
    { stream.copy_async(address, address, bytes) } -> std::same_as<status_t>;
    { stream.upload_async(address, bytes_view_t {target}) } -> std::same_as<status_t>;
    { stream.download_async(target, address) } -> std::same_as<status_t>;
    { stream.fill_async(address, byte_t {}, bytes) } -> std::same_as<status_t>;
};

/** What every vendor's executor answers: its vendor, and its streams, one per device in the order
 *  the caller named them, and the wait for all of them. */
template <typename executor_type_>
concept a_gpu_executor = a_gpu_stream<typename executor_type_::stream_t> &&
                         requires(executor_type_& executor, executor_type_ const& spawned, std::size_t index) {
                             { executor_type_::vendor_k } -> std::convertible_to<gpu_vendor_t>;
                             { spawned.size() } -> std::same_as<std::size_t>;
                             { executor.stream(index) } -> std::same_as<typename executor_type_::stream_t&>;
                             { executor.wait() } -> std::same_as<status_t>;
                         };

/** Whichever vendor's executor a VRAM call runs on, or none. */
using gpu_executor_t = std::variant<std::monostate, cuda_executor_t, hip_executor_t, metal_executor_t>;

/**
 *  @brief Spawns the executor of the one vendor every device in @p devices belongs to, over that
 *      vendor's driver in @p drivers, opening each stream's memory and kernels with
 *      @p memory_arguments.
 *
 *  One stream per distinct device over their vendor ordinals, which every shard there shares: the
 *  executor opens it, or adopts the device's entry of @p streams, which stays the caller's.
 *
 *  @par Statuses:
 *  - @c invalid_argument_k No device is named, one repeats beside @p streams, or a stream is null
 *    or a default one.
 *  - @c config_mismatch_k The @p devices span vendors, or a stream sits on another device than
 *    its entry names.
 *  - @c device_k The build drives no executor of their vendor, or a device refused its stream.
 */
template <typename... memory_arguments_>
expected<gpu_executor_t> spawn_gpu_executor(gpu_drivers_t& drivers, std::span<gpu_device_t const> devices,
                                            std::span<void* const> streams,
                                            memory_arguments_&... memory_arguments) noexcept {
    if (devices.empty() || devices.size() > gpu_devices_capacity_k)
        return {{}, {status_code_t::invalid_argument_k, "An executor names one to a listing's devices"}};
    int ordinals[gpu_devices_capacity_k] = {};
    std::size_t ordinals_count = 0;
    for (gpu_device_t const& device : devices) {
        if (device.vendor != devices[0].vendor)
            return {{}, {status_code_t::config_mismatch_k, "One executor drives one GPU vendor"}};
        int const ordinal = static_cast<int>(device.vendor_ordinal);
        std::size_t earlier = 0;
        while (earlier != ordinals_count && ordinals[earlier] != ordinal) ++earlier;
        // One stream per device drives every shard there, so a second would go unused.
        if (earlier != ordinals_count && !streams.empty())
            return {{}, {status_code_t::invalid_argument_k, "Each adopted stream needs its own device"}};
        if (earlier == ordinals_count) ordinals[ordinals_count++] = ordinal;
    }
    gpu_executor_t executor;
    status_t spawning {status_code_t::device_k, "The build drives no executor of the vendor"};
    auto const spawn = [&]<a_gpu_executor executor_type_>(std::type_identity<executor_type_> vendor) noexcept {
        if (executor_type_::vendor_k != devices[0].vendor) return false;
        auto [spawned, status] = executor_type_::spawn(
            driver_of(drivers, vendor), std::span<int const> {ordinals, ordinals_count}, streams, memory_arguments...);
        if (status.succeeded()) executor.template emplace<executor_type_>(std::move(spawned));
        spawning = status;
        return true;
    };
    spawn(std::type_identity<cuda_executor_t> {}) || spawn(std::type_identity<hip_executor_t> {}) ||
        spawn(std::type_identity<metal_executor_t> {});
    return {std::move(executor), spawning};
}

#pragma endregion Shared VRAM

/** Allocates off the host arena a call fanning out over @p executor carves its per-shard lists
 *  from, or refuses every request on an executor without streams. */
template <typename value_type_, a_gpu_executor executor_type_>
arena_allocator<value_type_, forkunion_allocator_t> host_allocator_of(executor_type_& executor) noexcept {
    if (!executor.size()) return {};
    return arena_allocator<value_type_, forkunion_allocator_t> {executor.stream(0).memory.host_arena};
}

/**
 *  @brief Frees every stream's contexts and run, once that stream drained, and the host arena, so
 *      memory a large call grew returns until the next call grows it again.
 *
 *  @par Statuses:
 *  - @c contended_k Another call holds the @p executor.
 *  - @c device_k A device failed its work, whose stream keeps its memory.
 */
template <a_gpu_executor executor_type_>
status_t release_scratch(executor_type_& executor) noexcept {
    auto [claim, claim_status] = executor.claim();
    if (failed(claim_status)) return claim_status;
    for (std::size_t index = 0; index != executor.size(); ++index) {
        typename executor_type_::stream_t& stream = executor.stream(index);
        if (status_t const drained = stream.wait(); failed(drained)) return drained;
        stream.memory.release(stream);
        stream.memory.host_arena.reset();
    }
    return status_code_t::success_k;
}

/** The position in @p executor of its stream on vendor ordinal @p ordinal, or its size where it
 *  drives none there: the one lookup a call pairs each shard with a stream through. */
template <a_gpu_executor executor_type_>
std::size_t stream_on(executor_type_ const& executor, std::size_t ordinal) noexcept {
    std::size_t stream = 0;
    while (stream != executor.size() && executor.stream(stream).ordinal != ordinal) ++stream;
    return stream;
}

/** The arena in GPU memory for each vendor's executor, unified with the host's on Metal. It never
 *  picks one with page-locked RAM, which is @ref pinned_arena. */
template <a_gpu_executor executor_type_>
struct gpu_arena_of;
template <>
struct gpu_arena_of<cuda_executor_t> {
    using type = cuda_device_arena_t;
    using pinned_allocator_t = cuda_pinned_allocator_t;
};
template <>
struct gpu_arena_of<hip_executor_t> {
    using type = hip_device_arena_t;
    using pinned_allocator_t = hip_pinned_allocator_t;
};
template <>
struct gpu_arena_of<metal_executor_t> {
    using type = metal_unified_arena_t;
};

/** Whether the devices finished everything the streams of @p executor were given: waits on every
 *  one of them, through no event a running call may be using, and gives the calling thread its
 *  device back. An Apple GPU's work keeps the buffers it uses, so nothing waits for it. */
template <a_gpu_executor executor_type_>
bool synchronize(executor_type_& executor) noexcept {
    if constexpr (std::is_same_v<executor_type_, metal_executor_t>) return true;
    else {
        caller_t<executor_type_> const caller {executor.stream(0).handle.api()};
        bool finished = true;
        for (std::size_t position = 0; position != executor.size(); ++position) {
            typename executor_type_::stream_t& stream = executor.stream(position);
            finished = succeeded(stream.bind()) &&
                       static_cast<int>(stream.handle.api().stream_synchronize(stream.handle)) == 0 && finished;
        }
        return finished;
    }
}

/** Page-locked RAM beside device memory, on one device: the alternative of @ref gpu_arena_t for
 *  outputs the host reads, which the kernels write to the device and a copy brings over behind
 *  them. A driver frees such pages without asking the stream, so no chunk is freed or reused before
 *  the copies into it ended. */
template <a_gpu_executor executor_type_>
struct pinned_arena {

    /** The executor whose streams write it. */
    using executor_t = executor_type_;
    using device_arena_t = typename gpu_arena_of<executor_type_>::type;
    using pinned_allocator_t = typename gpu_arena_of<executor_type_>::pinned_allocator_t;
    using pages_t = growing_arena<pinned_allocator_t>;

    /** Grows on the device of the first stream of @p executor and beside it, as the device arena it
     *  holds does; @p refused, where a refused free is reported, outlives the arena. */
    explicit pinned_arena(executor_type_ const& executor, status_t* refused = nullptr) noexcept
        : device_arena_(executor.stream(0), refused),
          pages_(pinned_allocator_t {executor.stream(0).handle.api(), device_arena_.device(), refused}) {}
    pinned_arena(pinned_arena&&) noexcept = default;
    pinned_arena& operator=(pinned_arena&&) noexcept = default;
    ~pinned_arena() noexcept { [[maybe_unused]] status_t const released = release(); }

    /** Carves @p count values on the device for kernels, as the device arena does. */
    template <typename value_type_>
    value_type_* allocate(std::size_t count) noexcept {
        return device_arena_.template allocate<value_type_>(count);
    }

    /** Carves @p count page-locked values from the newest chunk, or null when the driver refuses a
     *  wider one; page-locking may wait on the device, so a call carves before it submits. An index
     *  queues its own copies into them, so they count as unfinished until a wait. */
    template <typename value_type_>
    value_type_* allocate_pinned(std::size_t count) noexcept {
        if (wraps_on_multiply(count, sizeof(value_type_))) return nullptr;
        if (failed(device_arena_.bind())) return nullptr;
        std::byte* const carved = pages_.allocate(count * sizeof(value_type_), default_alignment_k);
        if (carved) copies_ = status_code_t::deferred_k;
        return reinterpret_cast<value_type_*>(carved);
    }

    /** Whether @p address lies in either memory, which the next @ref clear reuses or frees. */
    bool contains(void const* address) const noexcept {
        return device_arena_.contains(address) || contains_pinned(address);
    }

    /** Whether @p address lies in the page-locked RAM. */
    bool contains_pinned(void const* address) const noexcept { return pages_.contains(address); }

    /** Bytes the chunks hold in either memory. */
    std::size_t capacity() const noexcept { return device_arena_.capacity() + pages_.capacity(); }

    /** Whether the streams must finish before the next @ref clear, which reuses every page. */
    bool unsettled() const noexcept { return copies_ == status_code_t::deferred_k || device_arena_.unsettled(); }

    /** Rewinds the arena, so the previous call's outputs die, keeping only its widest chunks, or
     *  answers @c device_k, keeping them all, where the device cannot be selected. */
    status_t clear() noexcept {
        if (status_t const bound = device_arena_.bind(); failed(bound)) return bound;
        copies_ = status_code_t::success_k;
        return pages_.clear(), device_arena_.clear();
    }

    /** Frees every chunk, or answers @c device_k where the driver refused a free, or where the
     *  device cannot be selected, which leaves the page-locked ones allocated for good. */
    status_t release() noexcept {
        status_t const released = device_arena_.release();
        if (!pages_.capacity()) return released;
        // The driver frees pages under any context, but not without one
        if (status_t const bound = device_arena_.bind(); failed(bound)) return pages_.abandon(), bound;
        pages_.reset();
        return failed(released) ? released : pages_.upstream().refused();
    }

    /** Forgets every chunk in either memory, as the device arena does. */
    void abandon() noexcept {
        device_arena_.abandon(), pages_.abandon();
        copies_ = status_code_t::success_k;
    }

    /** Queues a copy of @p bytes of device memory at @p source to page-locked @p destination on
     *  @p stream, behind the call's kernels. */
    status_t download(typename executor_type_::stream_t& stream, void* destination, void const* source,
                      std::size_t bytes) noexcept {
        copies_ = status_code_t::deferred_k;
        if (status_t const bound = stream.bind(); failed(bound)) return bound;
        return stream.download_async({static_cast<byte_t*>(destination), bytes},
                                     reinterpret_cast<std::uintptr_t>(source));
    }

    /** Waits once for every copy queued on the first stream of @p executor, sleeping on its event,
     *  and so for an index's own copies where there is no other stream to queue them on. */
    status_t wait(executor_type_& executor) noexcept {
        status_t const waited = executor.stream(0).wait();
        if (succeeded(waited) && executor.size() == 1) copies_ = status_code_t::success_k;
        return waited;
    }

    int device() const noexcept { return device_arena_.device(); }

    /** What the calling thread has current, as the device arena answers. */
    caller_t<executor_type_> caller() const noexcept { return device_arena_.caller(); }

  private:

    /** What the kernels write. */
    device_arena_t device_arena_;

    /** The page-locked chunks the copies fill. */
    pages_t pages_;

    /** How the copies into the chunks stand: @c deferred_k until a wait on every stream since the
     *  last succeeds. */
    status_code_t copies_ = status_code_t::success_k;
};
using cuda_pinned_arena_t = pinned_arena<cuda_executor_t>;
using hip_pinned_arena_t = pinned_arena<hip_executor_t>;

/** An arena whose outputs land in page-locked RAM, beside the device memory its kernels write. */
template <typename arena_type_>
concept a_page_locked_arena = std::same_as<arena_type_, cuda_pinned_arena_t> ||
                              std::same_as<arena_type_, hip_pinned_arena_t>;

/** Device memory a C-layer call writes its outputs to, on the vendor and first device of the
 *  executor it was made for, page-locked RAM beside it, or none for host-resident calls. It keeps
 *  nothing of that executor, whose streams a call passes in, so it may be freed once they are gone
 *  and their devices finished. */
struct gpu_arena_t {
    std::variant<std::monostate, cuda_device_arena_t, cuda_pinned_arena_t, hip_device_arena_t, hip_pinned_arena_t,
                 metal_unified_arena_t>
        arena;

    /** Places the arena on @p executor 's vendor and first device; none for no GPU. A free the
     *  driver refuses is reported by @ref release and through @p refused, which outlives it. */
    static gpu_arena_t on(gpu_executor_t& executor, status_t* refused = nullptr) noexcept {
        gpu_arena_t placed;
        std::visit(
            [&]<typename executor_type_>(executor_type_& typed) noexcept {
                if constexpr (!std::is_same_v<executor_type_, std::monostate>)
                    placed.arena.template emplace<typename gpu_arena_of<executor_type_>::type>(typed.stream(0),
                                                                                               refused);
            },
            executor);
        return placed;
    }

    /** Places the arena where @ref on does, for outputs the host reads: page-locked RAM, or Apple's
     *  shared memory, which it reads already. */
    static gpu_arena_t in_ram_beside(gpu_executor_t& executor, status_t* refused = nullptr) noexcept {
        gpu_arena_t placed;
        if (cuda_executor_t* const cuda = std::get_if<cuda_executor_t>(&executor))
            placed.arena.emplace<cuda_pinned_arena_t>(*cuda, refused);
        else if (hip_executor_t* const hip = std::get_if<hip_executor_t>(&executor))
            placed.arena.emplace<hip_pinned_arena_t>(*hip, refused);
        else return on(executor, refused);
        return placed;
    }

    /** Whether outputs land in page-locked RAM beside the device, not where the kernels write. */
    bool page_locked() const noexcept {
        return std::visit(
            []<typename arena_type_>(arena_type_ const&) noexcept { return a_page_locked_arena<arena_type_>; }, arena);
    }

    /** Whether the arena lives on a device rather than nowhere. */
    explicit operator bool() const noexcept { return !std::holds_alternative<std::monostate>(arena); }

    /** The vendor ordinal of the arena's device, or -1 for none. */
    int device() const noexcept {
        return std::visit(
            []<typename arena_type_>(arena_type_ const& typed) noexcept {
                if constexpr (std::is_same_v<arena_type_, std::monostate>) return -1;
                else return typed.device();
            },
            arena);
    }

    /** Carves @p count values on the device, or null when it cannot grow or there is none. */
    template <typename value_type_>
    value_type_* allocate(std::size_t count) noexcept {
        return std::visit(
            [&]<typename arena_type_>(arena_type_& typed) noexcept -> value_type_* {
                if constexpr (std::is_same_v<arena_type_, std::monostate>) return nullptr;
                else return typed.template allocate<value_type_>(count);
            },
            arena);
    }

    /** Carves @p count page-locked values, or null when it cannot grow or @ref page_locked says
     *  it holds none. */
    template <typename value_type_>
    value_type_* allocate_pinned(std::size_t count) noexcept {
        return std::visit(
            [&]<typename arena_type_>(arena_type_& typed) noexcept -> value_type_* {
                if constexpr (a_page_locked_arena<arena_type_>)
                    return typed.template allocate_pinned<value_type_>(count);
                else return nullptr;
            },
            arena);
    }

    /** Whether @p address lies in page-locked RAM @ref allocate_pinned hands out. */
    bool contains_pinned(void const* address) const noexcept {
        return std::visit(
            [&]<typename arena_type_>(arena_type_ const& typed) noexcept {
                if constexpr (a_page_locked_arena<arena_type_>) return typed.contains_pinned(address);
                else return false;
            },
            arena);
    }

    /** Whether @p address lies in memory handed out since the last @ref clear. */
    bool contains(void const* address) const noexcept {
        return std::visit(
            [&]<typename arena_type_>(arena_type_ const& typed) noexcept {
                if constexpr (std::is_same_v<arena_type_, std::monostate>) return false;
                else return typed.contains(address);
            },
            arena);
    }

    /** Bytes the arena's chunks hold, none without a device. */
    std::size_t capacity() const noexcept {
        return std::visit(
            []<typename arena_type_>(arena_type_ const& typed) noexcept -> std::size_t {
                if constexpr (std::is_same_v<arena_type_, std::monostate>) return 0;
                else return typed.capacity();
            },
            arena);
    }

    /**
     *  @brief Rewinds the arena, so the previous call's outputs die, once every stream of
     *      @p executor finished with the chunks it frees and the pages it reuses; the calling
     *      thread keeps the device it had current.
     *
     *  @par Statuses:
     *  - @c device_k The @p executor drives no device of the arena's vendor, or one may still write
     *    the arena, which keeps every chunk as it is.
     */
    status_t clear(gpu_executor_t* executor) noexcept {
        return with_executor_(executor, [](auto& typed, auto& gpus) noexcept -> status_t {
            if (typed.unsettled() && !synchronize(gpus))
                return {status_code_t::device_k, "A device may still write the arena"};
            [[maybe_unused]] auto const caller = typed.caller();
            return typed.clear();
        });
    }

    /**
     *  @brief Queues a copy of @p bytes of host memory at @p source to @p destination in the arena
     *      on the first stream of @p executor; @p source must stay alive until @ref wait.
     *
     *  @par Statuses:
     *  - @c device_k The driver refused the copy, or @p executor drives no such device.
     */
    status_t upload(gpu_executor_t* executor, void* destination, void const* source, std::size_t bytes) noexcept {
        return with_executor_(executor, [&]<typename arena_type_>(arena_type_& typed, auto& gpus) noexcept -> status_t {
            if constexpr (std::is_same_v<arena_type_, metal_unified_arena_t>)
                return typed.upload(destination, source, bytes);
            else if (status_t const bound = gpus.stream(0).bind(); failed(bound)) return bound;
            else
                return gpus.stream(0).upload_async(reinterpret_cast<std::uintptr_t>(destination),
                                                   {static_cast<byte_t const*>(source), bytes});
        });
    }

    /**
     *  @brief Queues a copy of @p bytes of device memory at @p source to page-locked
     *      @p destination on the first stream of @p executor.
     *
     *  @par Statuses:
     *  - @c device_k The arena is not @ref page_locked, or as @ref upload.
     */
    status_t download(gpu_executor_t* executor, void* destination, void const* source, std::size_t bytes) noexcept {
        return with_executor_(executor, [&]<typename arena_type_>(arena_type_& typed, auto& gpus) noexcept -> status_t {
            if constexpr (a_page_locked_arena<arena_type_>)
                return typed.download(gpus.stream(0), destination, source, bytes);
            else return status_code_t::device_k;
        });
    }

    /** Frees the arena's memory, which no call and no device uses any more, or answers @c device_k
     *  where some stays allocated, as a driver refused its free; the calling thread keeps the
     *  device it had current. */
    status_t release() noexcept {
        return std::visit(
            [this]<typename arena_type_>(arena_type_& typed) noexcept -> status_t {
                if constexpr (std::is_same_v<arena_type_, std::monostate>) return {};
                else {
                    // Outlives the arena, whose destructor may select its device again
                    [[maybe_unused]] auto const caller = typed.caller();
                    status_t const released = typed.release();
                    arena.emplace<std::monostate>();
                    return released;
                }
            },
            arena);
    }

    /** Forgets the arena's memory, as a failed device may still write it, asking nothing of the
     *  driver; the arena then grows anew. Metal's stays, as no wait there returns before the device
     *  is done, failed or not. */
    void abandon() noexcept {
        std::visit(
            []<typename arena_type_>(arena_type_& typed) noexcept {
                if constexpr (!std::is_same_v<arena_type_, std::monostate> &&
                              !std::is_same_v<arena_type_, metal_unified_arena_t>)
                    typed.abandon();
            },
            arena);
    }

    /** Waits once for every copy queued on the first stream of @p executor; none is ever queued
     *  without a device. */
    status_t wait(gpu_executor_t* executor) noexcept {
        return with_executor_(executor, []<typename arena_type_>(arena_type_& typed, auto& gpus) noexcept -> status_t {
            if constexpr (std::is_same_v<arena_type_, metal_unified_arena_t>) return typed.wait();
            else if constexpr (a_page_locked_arena<arena_type_>) return typed.wait(gpus);
            else return gpus.stream(0).wait();
        });
    }

  private:

    /** What @p visitor answers for the arena and the GPUs of its vendor @p executor drives, success
     *  for no arena, and @c device_k for no such GPUs. */
    template <typename visitor_type_>
    status_t with_executor_(gpu_executor_t* executor, visitor_type_&& visitor) noexcept {
        return std::visit(
            [&]<typename arena_type_>(arena_type_& typed) noexcept -> status_t {
                if constexpr (std::is_same_v<arena_type_, std::monostate>) return {};
                else if (auto* const gpus = std::get_if<typename arena_type_::executor_t>(executor))
                    return visitor(typed, *gpus);
                else return {status_code_t::device_k, "The GPU cannot write the arena's memory"};
            },
            arena);
    }
};

/** One row a gather copies, on any vendor: the node whose stored row it reads, and the row of the
 *  outputs it writes. */
struct vram_gathered_row_t {
    u32_t node = 0;
    u32_t output_row = 0;
};

/** How the last load from a path read its parts onto the device: none yet, through host memory,
 *  or every part straight onto the device through cuFile. */
enum class vram_load_path_t : u8_t { none_k, host_copy_k, cufile_k };

#pragma region Kernel Symbols

/** The GPU kernels basic graphs and every design launch, the first template argument of each
 *  shared kernel template - dense @c cuda_kernel and @c amd_kernel, each modality's
 *  @c cuda_kernel - and the words of Apple's exported names. A design's own kernels take its own
 *  enum, such as @c dense::vram_dense_kernel_t. A vendor sizes its tables of loaded kernels by
 *  @c count_k. */
enum class vram_kernel_t : u32_t {

    // Graph Building
    /** Walks the graph for each entry of an insertion wave and selects its forward neighbors. */
    insert_k,

    /** Links the nodes an insertion wave picked back to the wave's nodes. */
    back_link_k,

    /** Walks the graph again for existing nodes and re-selects their neighbors. */
    refine_k,

    /** Walks the graph for each query and ranks its matches. */
    search_k,

    /** Walks the graph for each query by its sketch and writes its nearest nodes as its search's
     *  seeds. */
    seed_k,

    /** Scores every published node for each query, a range of nodes per walker, and ranks its
     *  matches exactly. */
    scan_k,

    /** Moves nodes' neighbor IDs between ID spaces, packing the survivors. */
    rebase_links_k,

    // Rounds

    /** Files every entry of a gather's runs under its nearest hub. */
    gather_neighborhoods_k,

    /** Re-stitches each neighborhood: all against all, then each entry's diverse links. */
    restitch_k,

    // Health Check

    /** Expands one depth of a health check from its root, marking ways to the root. */
    health_expand_k,

    /** Marks the reached entries that now link to an entry reaching the root. */
    health_recheck_k,

    /** Writes the entries outside the root's component in ascending order. */
    order_islands_k,

    /** Marks the islands linking into the root's component and their ways to the root. */
    health_islands_k,

    /** Propagates the least rank along the islands' links, both ways, naming their components. */
    island_components_k,

    /** Counts unlinked and underlinked entries and files each island's parent. */
    health_count_links_k,

    /** Labels the islands' roles and entries and counts the weak components. */
    label_islands_k,

    /** Links every island component through the root's component, with no distance. */
    heal_islands_k,

    // Reachability Audit
    /** Marks the reachability audit's landmark nodes reached and in the first frontier. */
    mark_landmarks_k,

    /** Expands the reachability frontier by one level. */
    reachability_sweep_k,

    /** Marks the nodes reaching back to the landmarks through a node that did a level earlier. */
    reachability_back_sweep_k,

    /** Counts the nodes no sweep reached, or that reach no landmark back, collecting their IDs. */
    reachability_islands_k,

    /** Counts, for every node, the reached nodes that point at it. */
    reached_in_links_k,

    /** Links each island into the graph the audit reached both ways. */
    reconnect_island_k,

    // Partitioning
    /** Places a split's part roots, one node per part, in the first frontier. */
    partition_roots_k,

    /** Proposes every frontier node to the unplaced nodes it links to, a growth round's first. */
    partition_propose_k,

    /** Counts the nodes a growth round proposed to each part. */
    partition_count_k,

    /** Places the proposed nodes of every part with room for the whole round. */
    partition_accept_k,

    /** Places the lowest-ID proposed nodes of every part a round overflows, up to its room. */
    partition_fill_k,

    /** Places every node no growth round reached in the smallest parts. */
    partition_islands_k,

    /** Marks the nodes linking into another part. */
    partition_picked_k,

    // Split Moves

    /** Moves every node's neighbors into its part's target, rebased through the slots. */
    split_links_k,

    /** Moves every node's ragged value into its part's target. */
    split_tape_k,

    // Gathers and Products

    /** Sums a batch's per-query counts into one word. */
    sum_counts_k,

    /** Packs every query's kept products back to back from its offset. */
    compact_products_k,

    /** Copies listed nodes' ragged values back to back into a caller's tape. */
    gather_tape_k,

    // Radius Walks

    /** Counts each query's entries within its radius. */
    within_count_k,

    /** Writes each query's entries within its radius from its scanned offset. */
    within_write_k,

    // Loads

    /** Widens a load's saved neighbors into padded rows of a basic graph, checking every ID. */
    widen_links_k,

    /** Stores a load's saved values into a basic graph's tape where a kit converts them. */
    load_values_k,

    /** Fills the sketch in front of every sequence of an insert's staged values. */
    sketch_values_k,

    /** The number of kernels, sizing the tables of loaded kernels. */
    count_k,
};

/** The role @p kernel scores in: a search for the walk ranking a query's matches, a build for the
 *  walks, merges and rounds that link the graph. */
constexpr score_role_t vram_kernel_role(vram_kernel_t kernel) noexcept {
    return kernel == vram_kernel_t::search_k || kernel == vram_kernel_t::scan_k ? score_role_t::search_k
                                                                                : score_role_t::build_k;
}

/** What a sketch phase reads: value @c v of the batch spans
 *  @b [offsets[v]+shift,offsets[v+1]+shift) of @c values, and @c tables is the kit's own. An
 *  insert's stored values take their sketches of @c sketch_bytes in front of them; a search's bare
 *  queries take them in rows of @c sketches, a sketch apart. */
struct vram_sketch_t {
    byte_t* values = nullptr;
    u64_t const* offsets = nullptr;
    u64_t shift = 0;
    u32_t count = 0;
    u32_t sketch_bytes = 0;
    byte_t const* tables = nullptr;
    byte_t* sketches = nullptr;
};

/** The Itanium spelling of @ref unum::usearch::utilities::vram_kernel_t, a sibling of every
 *  kernel's scope, as @c vram_kernel_symbol documents. */
constexpr char const* kernel_enum_mangling(vram_kernel_t) noexcept { return "NS0_9utilities13vram_kernel_tE"; }

/** Bytes of the longest symbol any kernel's spelling reaches, its terminator included. */
inline constexpr std::size_t vram_kernel_symbol_capacity_k = 256;

/** Nodes, as a power of two, one half of a save's or a load's bounce moves at most, so its two
 *  halves pin a few hundred megabytes at the widest nodes. */
inline constexpr u32_t crossing_nodes_log2_k = 19;

/** Bytes one checkpoint batch pins at most: its four driver calls, tens of microseconds together,
 *  stay under 1% of the 5 ms its transfer takes at 50 GB/s. */
inline constexpr std::size_t checkpoint_batch_bytes_k = std::size_t {256} << 20;

/** Rows, as a power of two, one staging window holds at most however narrow they are: a
 *  checkpoint batch, a half of the key staging and a batch verb's window on one shard, so a half
 *  of 8-byte keys pins 8 MiB. */
inline constexpr u32_t window_rows_log2_k = 20;

/** Rows one checkpoint batch of rows @p row_bytes wide moves: a power of two within
 *  @c checkpoint_batch_bytes_k, at least one and at most a window. */
constexpr std::size_t checkpoint_batch_rows(std::size_t row_bytes) noexcept {
    std::size_t const fitting = std::bit_floor(checkpoint_batch_bytes_k / max_of<std::size_t>(row_bytes, 1));
    return min_of(max_of<std::size_t>(fitting, 1), power_of_two<std::size_t>(window_rows_log2_k));
}

/** One kernel instantiation's symbol, as a module lookup takes it. */
struct vram_kernel_symbol_t {
    char text[vram_kernel_symbol_capacity_k] = {};
    std::size_t length = 0;

    /** Appends @p bytes of @p source, clipping at the capacity, which no kernel reaches. */
    void append(char const* source, std::size_t bytes) noexcept {
        for (std::size_t offset = 0; offset != bytes && length + 1 < vram_kernel_symbol_capacity_k; ++offset)
            text[length++] = source[offset];
        text[length] = 0;
    }
    void append(char const* source) noexcept { append(source, std::strlen(source)); }

    /** Appends @p name after its decimal length, as the mangling prefixes every source name. */
    void append_name(char const* name) noexcept {
        char digits[24];
        int const written = std::snprintf(digits, sizeof(digits), "%zu", std::strlen(name));
        append(digits, static_cast<std::size_t>(written));
        append(name);
    }

    /** Appends the decimal digits of @p value. */
    void append_value(unsigned long long value) noexcept {
        char digits[24];
        int const written = std::snprintf(digits, sizeof(digits), "%llu", value);
        append(digits, static_cast<std::size_t>(written));
    }
};

/** The one-letter builtin spelling of @c void or the unsigned integer @p value_type_ - @c v, then
 *  @c j, @c m or @c y, as the platform's widths name them, so @c u64_t spells as @c m on Linux and
 *  @c y elsewhere. */
template <typename value_type_>
constexpr char itanium_builtin() noexcept {
    if constexpr (std::is_void_v<value_type_>) return 'v';
    else if constexpr (std::is_same_v<value_type_, unsigned int>) return 'j';
    else if constexpr (std::is_same_v<value_type_, unsigned long>) return 'm';
    else {
        static_assert(std::is_same_v<value_type_, unsigned long long>, "Kernels take unsigned integers or void");
        return 'y';
    }
}

/** Appends one template argument: a type, an integer, @c nk_dtype_t, or an enum spelled by the
 *  @c kernel_enum_mangling overload beside it, found by its namespace - through @c unum::usearch,
 *  @c S0_, for @ref unum::usearch::utilities::vram_kernel_t, through the kernel's scope, @c S1_,
 *  for a design's own enum, or whole for a C enum. */
template <typename argument_type_>
void append_itanium_argument(vram_kernel_symbol_t& symbol, argument_type_ argument) noexcept {
    if constexpr (std::is_same_v<argument_type_, nk_dtype_t>) {
        symbol.append("L");
        symbol.append_name("nk_dtype_t");
        symbol.append_value(static_cast<unsigned long long>(argument));
        symbol.append("E");
    }
    else if constexpr (std::is_enum_v<argument_type_>) {
        symbol.append("L");
        symbol.append(kernel_enum_mangling(argument));
        symbol.append_value(static_cast<unsigned long long>(std::to_underlying(argument)));
        symbol.append("E");
    }
    else {
        char const builtin[2] = {itanium_builtin<argument_type_>(), 0};
        symbol.append("L");
        symbol.append(builtin);
        symbol.append_value(static_cast<unsigned long long>(argument));
        symbol.append("E");
    }
}

/** The tag a type argument travels as, beside the values. */
template <typename value_type_>
struct itanium_type {};

template <typename value_type_>
void append_itanium_argument(vram_kernel_symbol_t& symbol, itanium_type<value_type_>) noexcept {
    char const builtin[2] = {itanium_builtin<value_type_>(), 0};
    symbol.append(builtin);
}

/** Spells @c uuid128_t, @c S3_ being @c unum::usearch::utilities, which a kernel's leading
 *  @ref unum::usearch::utilities::vram_kernel_t argument introduces. */
inline void append_itanium_argument(vram_kernel_symbol_t& symbol, itanium_type<uuid128_t>) noexcept {
    symbol.append("NS3_9uuid128_tE");
}

/** Where the kernel's parameter struct lives: the kernel's own scope, or @c basic, whose arguments
 *  every modality kernel takes. */
enum class itanium_scope_t { kernel_k, basic_k };

/** The kernel's one parameter: a struct of @c scope, or a template of it instantiated with the
 *  kernel's own template argument at @c argument, counted from zero. */
struct itanium_parameter_t {
    char const* name;
    int argument = -1;
    itanium_scope_t scope = itanium_scope_t::kernel_k;

    itanium_parameter_t(char const* struct_name) noexcept : name(struct_name) {}
    itanium_parameter_t(char const* template_name, int template_argument,
                        itanium_scope_t template_scope = itanium_scope_t::kernel_k) noexcept
        : name(template_name), argument(template_argument), scope(template_scope) {}
};

/**
 *  @brief Spells the symbol of a kernel by its scope, name, template arguments and parameter, the
 *      kernel's one parameter being a struct, or a struct template, of that same scope or of
 *      @c basic.
 *
 *  The substitutions are fixed by that shape: @c S_ is @c unum, @c S0_ is @c unum::usearch, @c S1_
 *  is the scope and @c S2_ the kernel's template. A @ref unum::usearch::utilities::vram_kernel_t
 *  argument spells as @c NS0_9utilities13vram_kernel_tE, adding @c S3_ and @c S4_, of which only a
 *  @c uuid128_t reuses @c S3_. The parameter spells as @c NS1_ , the name's length, the name and
 *  @c E for the scope's own struct and as @c NS0_5basic , the name's length, the name and @c E for
 *  basic's - with @c I<T>E before the closing @c E when it reuses the kernel's template argument,
 *  @c T_ for the first and @c T<n-1>_ for the n-th. So
 *  @c sequence::cuda_kernel<vram_kernel_t::insert_k, u8_ampere_banded_overlap_kit_t, 1, u32_t, 0,
 *  4> over @c basic::vram_arguments<u32_t> spells, broken here at its components:
 *  @c _ZN4unum7usearch8sequence11cuda_kernel @c I @c LNS0_9utilities13vram_kernel_tE0E
 *  @c NS1_30u8_ampere_banded_overlap_kit_tE @c Lj1E @c j @c Lj0E @c Lj4E @c EEv
 *  @c NS0_5basic14vram_argumentsIT2_EE
 */
template <typename... arguments_types_>
void vram_kernel_symbol(vram_kernel_symbol_t& symbol, char const* scope, char const* kernel,
                        itanium_parameter_t parameter, arguments_types_... arguments) noexcept {
    symbol = {};
    symbol.append("_ZN4unum7usearch");
    symbol.append_name(scope);
    symbol.append_name(kernel);
    symbol.append("I");
    (append_itanium_argument(symbol, arguments), ...);
    symbol.append(parameter.scope == itanium_scope_t::basic_k ? "EEvNS0_5basic" : "EEvNS1_");
    symbol.append_name(parameter.name);
    if (parameter.argument == 0) symbol.append("IT_E");
    else if (parameter.argument > 0) {
        symbol.append("IT");
        symbol.append_value(static_cast<unsigned long long>(parameter.argument - 1));
        symbol.append("_E");
    }
    symbol.append("E");
}

#pragma endregion Kernel Symbols

} // namespace unum::usearch::utilities
