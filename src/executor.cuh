/**
 *  @file src/executor.cuh
 *  @author Ash Vardanian
 *  @date August 14, 2026
 *  @brief The executor, arena and outcome verbs every modality shares, which @c executor.cpp
 *      exports, and the foreign-stream checks a GPU executor's follow and accepts take.
 */
#pragma once

#include <cstring> // `std::memcpy` - device names

#include <limits>      // `std::numeric_limits` - the cap on the holds of an arena's outputs
#include <type_traits> // `std::underlying_type_t` - a mood as its C caller stored it
#include <utility>     // `std::move` - a spawned executor into its handle

#include "lib.hpp" // `usearch_arena_handle_t`, `propagate_error` - the handles & outcomes

#pragma region Executors

inline static util::status_t close_executor(usearch_executor_t executor) noexcept {
    if (!executor || !host_verbs().close(&executor->lifetime)) return {};
    return release_executor(*executor);
}

/** Closes the executor @p arguments name, unless a callback of the call it would wait on asks. */
inline static void serve_executor_close(usearch_executor_close_t& arguments) noexcept {
    if (arguments.executor && runs_holding_call(*arguments.executor))
        return propagate_error(usearch_status_contended_k, arguments.outcome, "A callback cannot close its executor"),
               void();
    propagate_error(close_executor(arguments.executor), arguments.outcome);
}

inline static void free_executor(usearch_executor_t executor) noexcept {
    if (!executor) return;
    [[maybe_unused]] util::status_t const closed = close_executor(executor);
    util::allocated_pointer<usearch_executor_handle_t, st::default_allocator_t> {executor}.reset();
}

/** Whether the devices finished everything the streams of @p executor were given: asks every stream
 *  while they exist, and repeats what the close found once they are gone. Memory a stream may have
 *  written is freed only after it answers true. */
inline static bool finished(usearch_executor_handle_t& executor) noexcept {
    bool const entered = host_verbs().enter(&executor.lifetime); // while inside, no close takes the streams
    // Refused, so this close returns once the one under way is done. A handler of a call this
    // executor runs would wait on itself there, but finds the streams, as the close waits for it
    if (!entered && !runs_holding_call(executor)) [[maybe_unused]]
        util::status_t const closed = close_executor(&executor);
    util::gpu_executor_t* const gpus = std::get_if<util::gpu_executor_t>(&executor.residency);
    bool const answered = gpus ? std::visit(
                                     []<typename kind_type_>(kind_type_& kind) noexcept {
                                         if constexpr (std::is_same_v<kind_type_, std::monostate>) return false;
                                         else return util::synchronize(kind);
                                     },
                                     *gpus)
                               : executor.drained.succeeded();
    if (entered) host_verbs().leave(&executor.lifetime);
    return answered;
}

/** Closes the lifetime of @p arena , waiting out the calls naming it, and releases its memory, or
 *  leaves it to the driver where a device may still write it; an arena closed before has nothing
 *  left to release. */
inline static util::status_t release_arena_memory(usearch_arena_t arena) noexcept {
    if (!host_verbs().close(&arena->lifetime)) return {};
    if (arena->device_memory.capacity() && !finished(*arena->executor)) abandon_arena(*arena);
    arena->memory.reset();
    util::status_t const released = arena->device_memory.release();
    host_verbs().settle(&arena->lifetime);
    // Metal frees even what a failed device was writing, so only the arena remembers that failure
    return first_failure({released, arena->refused});
}

inline static util::status_t close_arena(usearch_arena_t arena) noexcept {
    if (!arena) return {};
    // Held to the end, so a second close returns only once the memory is gone
    fu::standard_atomic_ref<call_claim_t> const holder(arena->holder);
    while (holder.exchange(call_claim_t::held_k, std::memory_order_seq_cst) == call_claim_t::held_k)
        host_verbs().wait_while_claimed(&arena->holder);
    util::status_t const released = outputs_held(arena) ? util::status_t {util::status_code_t::contended_k,
                                                                          "The arena's outputs are held"}
                                                        : release_arena_memory(arena);
    release_arena(arena);
    return released;
}

inline static void free_arena(usearch_arena_t arena) noexcept {
    if (!arena) return;
    [[maybe_unused]] util::status_t const released = release_arena_memory(arena);
    util::allocated_pointer<usearch_arena_handle_t, st::default_allocator_t> {arena}.reset();
}

inline static void release_arena_outputs(usearch_arena_t arena) noexcept {
    if (!arena) return;
    auto holds = fu::standard_atomic_ref<util::u32_t>(arena->holds);
    util::u32_t counted = holds.load(std::memory_order_relaxed);
    do
        if (!counted) return;
    // A plain fetch_sub would wrap where nothing is held
    while (!holds.compare_exchange_weak(counted, counted - 1, std::memory_order_release, std::memory_order_relaxed));
}

inline static util::status_t hold_arena_outputs(usearch_arena_t arena) noexcept {
    if (!arena) return {util::status_code_t::uninitialized_k, "The arena must not be null"};
    auto holds = fu::standard_atomic_ref<util::u32_t>(arena->holds);
    util::u32_t counted = holds.load(std::memory_order_relaxed);
    do
        if (counted == (std::numeric_limits<util::u32_t>::max)())
            return {util::status_code_t::overflow_k, "The arena's outputs are held too often"};
    // A plain fetch_add would wrap past the most holds, back to none
    while (!holds.compare_exchange_weak(counted, counted + 1, std::memory_order_seq_cst, std::memory_order_relaxed));
    // Counted, then the holder, then the close, as a close lets go of the arena only once it closed
    bool const held = fu::standard_atomic_ref<call_claim_t>(arena->holder).load(std::memory_order_seq_cst) ==
                      call_claim_t::held_k;
    bool const closed = host_verbs().closed(&arena->lifetime);
    if (!held && !closed) return {};
    release_arena_outputs(arena);
    if (closed) return {util::status_code_t::uninitialized_k, "The arena is closed"};
    return {util::status_code_t::contended_k, "The arena serves another call"};
}

inline static prepared_call_t serve_arena_init(usearch_arena_init_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.arena)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The call needs an output for the arena"),
               prepared;
    *arguments.arena = nullptr;
    util::allocated_pointer<usearch_arena_handle_t, st::default_allocator_t> arena =
        util::allocate_unique<usearch_arena_handle_t>(st::default_allocator_t {});
    if (!arena)
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to allocate the arena"), prepared;
    // A VRAM executor writes its outputs on its vendor's first stream, and copies those the host
    // reads to page-locked memory behind them; every other executor computes on the host.
    usearch_executor_t const executor = arguments.executor;
    if (executor && !host_verbs().enter(&executor->lifetime))
        return propagate_error(usearch_status_uninitialized_k, outcome, "The executor is closed"), prepared;
    // Inside until the outcome is final, as a close destroys the stream read here
    if (executor) prepared.entered = &executor->lifetime;
    arena->executor = executor;
    std::underlying_type_t<usearch_residency_t> const residency = util::stored_enum_value(arguments.residency);
    if (executor && residency == usearch_residency_unknown_k)
        return propagate_error(usearch_status_invalid_argument_k, outcome,
                               "An executor's arena must name its residency, RAM or VRAM"),
               prepared;
    if (residency != usearch_residency_unknown_k && residency != usearch_residency_ram_k &&
        residency != usearch_residency_vram_k)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "An arena's outputs live in RAM or VRAM"),
               prepared;
    util::gpu_executor_t* const devices = executor ? std::get_if<util::gpu_executor_t>(&executor->residency) : nullptr;
    if (residency == usearch_residency_vram_k && !devices)
        return propagate_error(usearch_status_device_k, outcome, "Only a VRAM executor makes an arena of its memory"),
               prepared;
    if (devices) {
        arena->device_memory = residency == usearch_residency_vram_k
                                   ? util::gpu_arena_t::on(*devices, &arena->refused)
                                   : util::gpu_arena_t::in_ram_beside(*devices, &arena->refused);
        arena->outputs_residency = arguments.residency;
        arena->arrow_device = arrow_device_of(arena->device_memory, arguments.residency);
    }
    *arguments.arena = arena.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_gpu_devices(usearch_gpu_devices_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    std::span<util::gpu_device_t const> const listed = gpu_devices();
    std::size_t const copied = arguments.devices ? util::min_of(listed.size(), arguments.devices_capacity) : 0;
    for (std::size_t position = 0; position != copied; ++position) {
        util::gpu_device_t const& device = listed[position];
        usearch_gpu_device_t& entry = arguments.devices[position];
        gpu_class_t const gpu_class = pick_gpu_class(device.vendor, gpu_classes_loaded(position),
                                                     usearch_gpu_class_unknown_k);
        entry = {static_cast<usearch_gpu_vendor_t>(device.vendor),
                 device.vendor_ordinal,
                 static_cast<usearch_gpu_class_t>(gpu_class),
                 device.compute_units,
                 device.memory_bytes,
                 {}};
        std::memcpy(entry.name, device.name, sizeof(entry.name));
    }
    if (arguments.devices_count) *arguments.devices_count = listed.size();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

/** Finds the GPU @p name spells in the listing, writing its position into @p device. */
inline static usearch_status_t device_from_name(usearch_bytes_view_t name, std::int32_t* device) noexcept {
    if (!device) return usearch_status_invalid_argument_k;
    util::gpu_device_t named;
    if (util::status_t const read = util::read_device_name(as_text(name), named); failed(read))
        return static_cast<usearch_status_t>(read.code);
    std::span<util::gpu_device_t const> const listed = gpu_devices();
    for (std::size_t position = 0; position != listed.size(); ++position)
        if (listed[position].vendor == named.vendor && listed[position].vendor_ordinal == named.vendor_ordinal)
            return *device = static_cast<std::int32_t>(position), usearch_status_success_k;
    return usearch_status_device_k;
}

inline static prepared_call_t serve_executor_for_ram(usearch_executor_for_ram_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.executor)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The call needs an output for the executor"),
               prepared;
    *arguments.executor = nullptr;
    auto const [ceiling, pick_status] = pick_cpu_ceiling(arguments.cpu_class_ceiling);
    if (failed(pick_status)) return propagate_error(pick_status, outcome), prepared;
    util::allocated_pointer<usearch_executor_handle_t, st::default_allocator_t> executor =
        util::allocate_unique<usearch_executor_handle_t>(st::default_allocator_t {});
    if (!executor)
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to allocate the executor"), prepared;
    if (!spawn_ram_executor(*executor, arguments.threads, ceiling, arguments.ram, arguments.scratch_limit, outcome))
        return prepared;
    threads_of(*executor)->park(); // until the first call, which wakes them
    *arguments.executor = executor.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_executor_for_vram(usearch_executor_for_vram_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.executor)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The call needs an output for the executor"),
               prepared;
    *arguments.executor = nullptr;
    // Listing every device reads the ceiling, so a value no class takes is refused before it.
    if (util::stored_enum_value(arguments.gpu_class_ceiling) != usearch_gpu_class_unknown_k &&
        !listed(gpu_classes_k, arguments.gpu_class_ceiling))
        return propagate_error(usearch_status_invalid_argument_k, outcome, "No GPU class has that value"), prepared;
    usearch_vram_options_t vram = arguments.vram;
    std::span<util::gpu_device_t const> const listed = gpu_devices();
    // An index must name its devices, while an executor naming none drives every one of a kind
    util::growing_buffer<std::int32_t> every {util::global_allocator};
    if (!vram.devices || !vram.devices_count) {
        if (arguments.streams)
            return propagate_error(usearch_status_invalid_argument_k, outcome,
                                   "Streams pair with the devices named beside them"),
                   prepared;
        if (failed(every_known_gpu(arguments.gpu_class_ceiling, every)))
            return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to list the devices"), prepared;
        if (listed.empty()) return propagate_error(usearch_status_device_k, outcome, "No GPU answers"), prepared;
        if (every.empty())
            return propagate_error(usearch_status_unsupported_k, outcome, "No carried GPU class fits the devices"),
                   prepared;
        vram.devices = every.data(), vram.devices_count = every.size();
    }
    // One stream per device drives every shard there, so a second would go unused.
    for (std::size_t later = 1; arguments.streams && later != vram.devices_count; ++later)
        for (std::size_t earlier = 0; earlier != later; ++earlier)
            if (vram.devices[earlier] == vram.devices[later])
                return propagate_error(usearch_status_invalid_argument_k, outcome,
                                       "Each adopted stream needs its own device"),
                       prepared;
    // The ABI names USearch ordinals, which the listing resolves to each vendor's own; the spawn
    // keeps one stream per distinct device.
    util::growing_buffer<util::gpu_device_t> devices {util::global_allocator};
    if (failed(devices.resize(vram.devices_count)))
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to list the devices"), prepared;
    for (std::size_t shard = 0; shard != devices.size(); ++shard) {
        std::size_t const ordinal = static_cast<std::size_t>(vram.devices[shard]);
        if (ordinal >= listed.size())
            return propagate_error(usearch_status_device_k, outcome, "A device position is past the listing"), prepared;
        devices[shard] = listed[ordinal];
    }
    auto const [placement, placed_status] = resolve_placement(vram, arguments.gpu_class_ceiling);
    if (failed(placed_status) && placed_status != util::status_code_t::config_mismatch_k)
        return propagate_error(placed_status, outcome), prepared;
    std::span<void* const> const streams = arguments.streams
                                               ? std::span<void* const> {arguments.streams, devices.size()}
                                               : std::span<void* const> {};
    util::allocated_pointer<usearch_executor_handle_t, st::default_allocator_t> executor =
        util::allocate_unique<usearch_executor_handle_t>(st::default_allocator_t {});
    if (!executor)
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to allocate the executor"), prepared;
    std::size_t scratch_limit = arguments.scratch_limit;
    auto [spawned, status] = spawn_gpu_executor(gpu_drivers(), devices, streams, gpu_runtime(), scratch_limit);
    if (failed(status)) return propagate_error(status, outcome), prepared;
    executor->residency.emplace<util::gpu_executor_t>(std::move(spawned));
    executor->computes_in = usearch_residency_vram_k;
    *arguments.executor = executor.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_executor_for_nvme(usearch_executor_for_nvme_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    usearch_nvme_options_t const& nvme = arguments.nvme;
    if (!arguments.executor)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The call needs an output for the executor"),
               prepared;
    *arguments.executor = nullptr;
    if (nvme.paths_count && !nvme.paths)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The paths must name storage"), prepared;
    auto const [ceiling, pick_status] = pick_cpu_ceiling(arguments.cpu_class_ceiling);
    if (failed(pick_status)) return propagate_error(pick_status, outcome), prepared;

    // A transport identifier names a namespace outside the kernel, which only a userspace engine
    // reaches, so one executor serves either kernel paths or transport identifiers, never a mix.
    std::size_t transport_ids = 0;
    [[maybe_unused]] std::size_t pcie_ids = 0;
    for (std::size_t path = 0; path != nvme.paths_count; ++path) {
        std::string_view const named = as_text(nvme.paths[path]);
        transport_ids += util::names_transport_id(named);
        pcie_ids += named.starts_with("spdk://") || named.find("trtype:PCIe") != std::string_view::npos;
    }
    if (transport_ids && transport_ids != nvme.paths_count)
        return propagate_error(usearch_status_config_mismatch_k, outcome,
                               "Kernel paths and transport identifiers need different engines"),
               prepared;
    if (util::stored_enum_value(arguments.nvme_class) != usearch_nvme_class_unknown_k &&
        !listed(nvme_classes_k, arguments.nvme_class))
        return propagate_error(usearch_status_invalid_argument_k, outcome, "Unknown NVMe class"), prepared;
    usearch_nvme_class_t const nvme_class = arguments.nvme_class;
    if (nvme_class != usearch_nvme_class_unknown_k &&
        (nvme_class == usearch_nvme_class_linux_spdk_k) != (transport_ids != 0))
        return propagate_error(usearch_status_config_mismatch_k, outcome,
                               "SPDK serves transport identifiers, and the kernel engines serve paths"),
               prepared;
    // Zero leaves each call's depth to the block queues of the media it reads.
    util::io_queue_config_t config;
    switch (nvme_class) {
    case usearch_nvme_class_posix_k: config.nvme_class = util::nvme_class_t::posix_k; break;
    case usearch_nvme_class_linux_aio_k: config.nvme_class = util::nvme_class_t::linux_aio_k; break;
    case usearch_nvme_class_linux_uring_k: config.nvme_class = util::nvme_class_t::linux_uring_k; break;
    case usearch_nvme_class_linux_uring_passthrough_k:
        config.nvme_class = util::nvme_class_t::linux_uring_passthrough_k;
        break;
    case usearch_nvme_class_windows_ioring_k: config.nvme_class = util::nvme_class_t::windows_ioring_k; break;
    default: break;
    }
    if (transport_ids) {
#if USEARCH_WITH_LINUX_SPDK
        // Fabrics copy every byte through a socket, so only PCIe controllers need DMA hugepages.
        util::linux_spdk_process_t::config_t environment;
        environment.memory = pcie_ids ? util::linux_spdk_memory_t::hugepages_k
                                      : util::linux_spdk_memory_t::plain_pages_k;
        // The environment's scan probes only the controllers these paths name
        util::growing_buffer<spdk_pci_addr> pci_addresses {util::global_allocator};
        if (util::failed(pci_addresses.reserve_exactly(nvme.paths_count)))
            return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to list the controllers"), prepared;
        for (std::size_t path = 0; path != nvme.paths_count; ++path)
            if (auto const [address, address_status] = util::pci_address_of(as_text(nvme.paths[path]));
                util::succeeded(address_status))
                pci_addresses.push_back_reserved(address);
        environment.pci_addresses = util::to_writable_span(pci_addresses);
        if (util::status_t const acquired = util::linux_spdk_runtime().acquire<fu::standard_yield_t>(environment);
            util::failed(acquired))
            return propagate_error(acquired, outcome), prepared;
        config.nvme_class = util::nvme_class_t::linux_spdk_k;
#else
        return propagate_error(usearch_status_unsupported_k, outcome, "Transport identifiers need an SPDK build"),
               prepared;
#endif
    }
    util::allocated_pointer<usearch_executor_handle_t, st::default_allocator_t> executor =
        util::allocate_unique<usearch_executor_handle_t>(st::default_allocator_t {});
    if (!executor)
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to allocate the executor"), prepared;
    if (!spawn_nvme_executor(*executor, arguments.threads, {nvme.paths, nvme.paths_count}, arguments.ram, config,
                             ceiling, arguments.scratch_limit, outcome))
        return prepared;
    threads_of(*executor)->park(); // until the first call, which wakes them
    *arguments.executor = executor.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_executor_drain(usearch_executor_drain_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    std::underlying_type_t<usearch_mood_t> const mood = util::stored_enum_value(arguments.mood);
    if (mood != usearch_mood_parked_k && mood != usearch_mood_spinning_k)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "Unknown mood"), prepared;
    // A null executor runs every call to completion before returning, so nothing waits behind it.
    if (!arguments.executor) return propagate_error(usearch_status_success_k, outcome, nullptr), prepared;
    usearch_executor_handle_t& executor = *arguments.executor;
    if (runs_holding_call(executor))
        return propagate_error(usearch_status_contended_k, outcome, "A callback cannot drain its executor"), prepared;
    if (!host_verbs().enter(&executor.lifetime))
        return propagate_error(usearch_status_uninitialized_k, outcome, "The executor is closed"), prepared;
    prepared.entered = &executor.lifetime;
    // Held through the park and the device drain, so no submitter joins or dispatches meanwhile.
    take_idle_claim(executor);
    // Threads spin after every dispatch already, so only parking needs a word to them.
    if (util::ram_executor<fu::pool_t>* const threads = threads_of(executor);
        threads && arguments.mood != usearch_mood_spinning_k)
        threads->park();
    util::status_t const drained = drain_streams(executor);
    host_verbs().release_claim(&executor.holding_call.claim);
    propagate_error(drained, outcome);
    return prepared;
}

inline static prepared_call_t serve_executor_stream(usearch_executor_stream_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.executor)
        return propagate_error(usearch_status_uninitialized_k, outcome, "The executor must not be null"), prepared;
    if (!arguments.stream)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The call needs an output for the stream"),
               prepared;
    *arguments.stream = nullptr;
    propagate_error(
        visit_executor_stream(*arguments.executor, arguments.position, prepared,
                              [&]<typename kind_type_>(kind_type_&, typename kind_type_::stream_t& stream) noexcept {
                                  if constexpr (std::is_same_v<kind_type_, util::metal_executor_t>)
                                      *arguments.stream = stream.handle.queue();
                                  else if constexpr (std::is_same_v<kind_type_, util::cuda_executor_t>)
                                      *arguments.stream = static_cast<util::cuda_stream_handle_t>(stream.handle);
                                  else *arguments.stream = static_cast<util::hip_stream_handle_t>(stream.handle);
                                  return util::status_t {};
                              }),
        outcome);
    return prepared;
}

/** Answers whether the foreign stream @p foreign sits on the device @p stream queues on. The null,
 *  legacy and per-thread handles name the default streams of whichever device is current, which a
 *  consumer means as this device's, so they pass without asking the driver. */
inline static util::status_t foreign_stream_on_device(util::cuda_executor_t::stream_t& stream, void* foreign) noexcept {
    if (reinterpret_cast<std::uintptr_t>(foreign) <= 2) return {};
    util::cuda_api_t const& api = stream.handle.api();
    util::cuda_context_handle_t context = nullptr;
    if (api.stream_get_context(static_cast<util::cuda_stream_handle_t>(foreign), &context) != util::cuda_success_k)
        return {util::status_code_t::device_k, "The driver could not name the stream's context"};
    if (context != util::cuda_primary_context(api, stream.ordinal))
        return {util::status_code_t::config_mismatch_k, "The stream sits on another device"};
    return {};
}

inline static util::status_t foreign_stream_on_device(util::hip_executor_t::stream_t& stream, void* foreign) noexcept {
    if (reinterpret_cast<std::uintptr_t>(foreign) <= 2) return {};
    int device = -1;
    if (stream.handle.api().stream_get_device(static_cast<util::hip_stream_handle_t>(foreign), &device) !=
        util::hip_success_k)
        return {util::status_code_t::device_k, "The runtime could not name the stream's device"};
    if (device < 0 || static_cast<std::size_t>(device) != stream.ordinal)
        return {util::status_code_t::config_mismatch_k, "The stream sits on another device"};
    return {};
}

/** Queues on @p stream a wait for the foreign event @p event points at, or for what the foreign
 *  @p foreign queued so far, through the stream's own event, its device bound, as @c follow_foreign
 *  asks it to; a null event behind @p event leaves nothing to wait for. */
template <typename stream_handle_type_, typename event_handle_type_, auto success_, typename stream_type_>
inline static util::status_t queue_foreign_wait(stream_type_& stream, void* event, void* foreign) noexcept {
    if (util::status_t const bound = stream.bind(); bound.failed()) return bound;
    event_handle_type_ awaited = nullptr;
    if (foreign) {
        // The mark is this stream's own event, which a driver records only on its device's streams
        if (util::status_t const placed = foreign_stream_on_device(stream, foreign); placed.failed()) return placed;
        if (stream.event.record(static_cast<stream_handle_type_>(foreign)).failed())
            return {util::status_code_t::device_k, "The foreign stream refused the mark"};
        awaited = static_cast<event_handle_type_>(stream.event);
    }
    else awaited = *static_cast<event_handle_type_ const*>(event);
    if (!awaited) return {}; // Arrow's producer had nothing left to wait for
    if (stream.handle.api().stream_wait_event(stream.handle, awaited, 0) != success_)
        return {util::status_code_t::device_k, "The stream refused the foreign wait"};
    return {};
}

inline static util::status_t follow_foreign(util::cuda_executor_t::stream_t& stream, void* event,
                                            void* foreign) noexcept {
    return queue_foreign_wait<util::cuda_stream_handle_t, util::cuda_event_handle_t, util::cuda_success_k>(
        stream, event, foreign);
}

inline static util::status_t follow_foreign(util::hip_executor_t::stream_t& stream, void* event,
                                            void* foreign) noexcept {
    return queue_foreign_wait<util::hip_stream_handle_t, util::hip_event_handle_t, util::hip_success_k>(stream, event,
                                                                                                        foreign);
}

inline static prepared_call_t serve_executor_follow(usearch_executor_follow_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    usearch_executor_t const executor = arguments.executor;
    if (!executor)
        return propagate_error(usearch_status_uninitialized_k, outcome, "The executor must not be null"), prepared;
    if (!arguments.event == !arguments.stream)
        return propagate_error(usearch_status_invalid_argument_k, outcome,
                               "The call needs either an event or a stream to follow"),
               prepared;
    // Entered first, so a closing executor answers as closed, not as held by its own close
    if (!host_verbs().enter(&executor->lifetime))
        return propagate_error(usearch_status_uninitialized_k, outcome, "The executor is closed"), prepared;
    prepared.entered = &executor->lifetime;
    // The wait queues on a stream a call may drive, so it holds the executor as a call does
    holding_call_t& call = executor->holding_call;
    if (!host_verbs().take_claim(&call.claim))
        return propagate_error(usearch_status_contended_k, outcome, "A call holds the executor"), prepared;
    util::status_t const followed = visit_executor_stream(
        *executor, arguments.position, prepared,
        [&]<typename kind_type_>(kind_type_& kind, typename kind_type_::stream_t& stream) noexcept -> util::status_t {
            if constexpr (std::is_same_v<kind_type_, util::metal_executor_t>)
                return {util::status_code_t::unsupported_k, "A Metal queue waits on no foreign mark"};
            else {
                auto [claim, claim_status] = kind.claim();
                if (claim_status.failed()) return claim_status;
                auto const caller = caller_of<kind_type_>();
                return follow_foreign(stream, arguments.event, arguments.stream);
            }
        });
    host_verbs().release_claim(&call.claim);
    propagate_error(followed, outcome);
    return prepared;
}

inline static prepared_call_t serve_executor_accepts(usearch_executor_accepts_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.executor)
        return propagate_error(usearch_status_uninitialized_k, outcome, "The executor must not be null"), prepared;
    propagate_error(
        visit_executor_stream(
            *arguments.executor, arguments.position, prepared,
            [&]<typename kind_type_>(kind_type_&, typename kind_type_::stream_t& stream) noexcept -> util::status_t {
                if constexpr (std::is_same_v<kind_type_, util::metal_executor_t>)
                    return {util::status_code_t::unsupported_k, "A Metal queue names no foreign stream's device"};
                else return foreign_stream_on_device(stream, arguments.stream);
            }),
        outcome);
    return prepared;
}

#pragma endregion Executors
