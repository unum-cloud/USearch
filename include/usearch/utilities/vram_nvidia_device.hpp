/**
 *  @file include/usearch/utilities/vram_nvidia_device.hpp
 *  @author Ash Vardanian
 *  @date July 22, 2026
 *  @brief Host-side vocabulary for driving one NVIDIA GPU - the driver, specs, streams, memory.
 *
 *  The library never links @c libcuda or the CUDA runtime:
 *  @ref unum::usearch::utilities::cuda_api_t opens the driver and resolves the entry points
 *  USearch calls into one table, which stays empty where the driver is absent, so NVIDIA then
 *  lists no devices and the binary still loads. Its caller loads it once and hands it to every
 *  executor, allocator and stream it builds. Kernels reach a device as fatbins compiled ahead of
 *  time and embedded in the library, loaded by @ref unum::usearch::utilities::cuda_module_t and
 *  launched by name, since NVCC's fatbin registration would link the runtime outright.
 *
 *  Plain C++ needing no CUDA SDK, hence the @c .hpp extension: the few driver types, constants and
 *  prototypes USearch calls are spelled here, copied from the driver's stable ABI, so any host
 *  compiler builds it. The warp policy the shared walk code is written against lives in
 *  @c vram_nvidia_device.cuh. The flat @c a_cuda_allocator exposes @c std::allocator's call surface
 *  with the stream bound at construction; the @c a_cuda_reservable_allocator is the flat storage
 *  backend, a reserve-once / commit-on-demand range whose base survives growth. Nothing models
 *  both.
 *
 *  GPUDirect Storage follows the same rule: @ref unum::usearch::utilities::cufile_api_t opens
 *  @c libcufile.so.0 beside the driver and spells the few structures it passes, so no cuFile
 *  header is included and nothing links it. The cuFile driver is process-wide, opened at the first
 *  load through it and never closed here, since the library closes it at exit. A read lands under
 *  the CUDA context current on the calling thread, as the range it lands in was registered.
 */
#pragma once

#include <cstddef> // `std::size_t` - byte counts
#include <cstdint> // `std::uintptr_t` - device pointers as integers

#include <array>       // `std::array` - the null streams of a call without an executor
#include <bitset>      // `std::bitset` - the devices a range maps its slabs for
#include <memory>      // `std::unique_ptr` - owned device allocations
#include <mutex>       // `std::lock_guard` - the pinned slots' hold
#include <span>        // `std::span` - the device list an executor opens over, a fatbin's bytes
#include <type_traits> // `std::is_trivially_copyable_v` - a launch's arguments travel as bytes
#include <utility>     // `std::move`, `std::exchange`, `std::swap` - moved owners

#include <forkunion/atomics.hpp>  // `fu::standard_atomic_ref` - the mapped and committed byte counts
#include <forkunion/locks.hpp>    // `fu::spin_mutex_t`, `fu::fair_mutex<>` - the pinned slots, the kernel tables
#include <forkunion/topology.hpp> // `fu::volume_ram` - the unified storage's host-memory budget
#include <forkunion/types.hpp>    // `fu::round_up_to_multiple` - an arena's growth

#include <smashtable/shared.hpp> // `st::default_allocator_t` - the executor's stream records

#include "usearch/utilities/blocking_files.hpp" // `shared_library_t` - the driver opened at load
#include "usearch/utilities/ram_buffers.hpp"    // `growing_buffer` - an executor's table of contexts
#include "usearch/utilities/ram_device.hpp" // `forkunion_allocator_t`, `fu_memory_domain_id_of_pci` - pinned placement
#include "usearch/utilities/types.hpp"      // `gpu_device_t`, `gpu_devices_capacity_k` - the GPUs a machine lists

namespace unum::usearch::utilities {

#pragma region Driver ABI

/** The driver's status word, @c CUresult, naming the few values USearch tells apart; any other is
 *  a failure. */
enum cuda_result_t : int {
    cuda_success_k = 0,
    cuda_error_not_initialized_k = 3,
    cuda_error_invalid_device_k = 101,
    cuda_error_not_ready_k = 600,
};

/** A device address, @c CUdeviceptr, which unified addressing shares with the host. */
using cuda_device_address_t = unsigned long long;

/** The driver's opaque handles: @c CUcontext, @c CUstream, @c CUevent, @c CUmodule and
 *  @c CUfunction. */
using cuda_context_handle_t = struct cuda_context_opaque_t*;
using cuda_stream_handle_t = struct cuda_stream_opaque_t*;
using cuda_event_handle_t = struct cuda_event_opaque_t*;
using cuda_module_handle_t = struct cuda_module_opaque_t*;
using cuda_function_handle_t = struct cuda_function_opaque_t*;

/** The @c CUdevice_attribute values USearch queries. */
enum cuda_device_attribute_t : int {
    cuda_attribute_warp_size_k = 10,
    cuda_attribute_multiprocessor_count_k = 16,
    cuda_attribute_compute_capability_major_k = 75,
    cuda_attribute_compute_capability_minor_k = 76,
    cuda_attribute_shared_memory_per_multiprocessor_k = 81,
    cuda_attribute_shared_memory_per_block_optin_k = 97,
    cuda_attribute_reserved_shared_memory_per_block_k = 111,
};

/** The @c CUfunction_attribute USearch reads and raises, the dynamic shared memory a launch may ask
 *  for. */
inline constexpr int cuda_function_dynamic_shared_bytes_k = 8;

/** The @c CUmem_advise values USearch gives unified memory. */
enum cuda_memory_advice_t : int {
    cuda_advise_read_mostly_k = 1,
    cuda_advise_preferred_location_k = 3,
    cuda_advise_accessed_by_k = 5,
};

/** Where memory lives, @c CUmemLocation: a device ordinal, or the host. */
struct cuda_memory_location_t {
    inline static constexpr int device_k = 1, host_k = 2;
    int type = 0;
    int id = 0;
};

/** How @c cuMemCreate backs one physical slab, @c CUmemAllocationProp. */
struct cuda_allocation_properties_t {
    inline static constexpr int pinned_k = 1;
    int type = 0;
    int requested_handle_types = 0;
    cuda_memory_location_t location;
    void* win32_handle_metadata = nullptr;
    struct allocation_flags_t {
        unsigned char compression_type = 0;
        unsigned char gpu_direct_rdma_capable = 0;
        unsigned short usage = 0;
        unsigned char reserved[4] = {};
    };
    allocation_flags_t allocation_flags;
};

/** Who may touch a mapped range and how, @c CUmemAccessDesc. */
struct cuda_access_descriptor_t {
    inline static constexpr int read_write_k = 3;
    cuda_memory_location_t location;
    int flags = 0;
};

/** One pitched copy, @c CUDA_MEMCPY2D; USearch names both sides by unified address. */
struct cuda_copy_2d_t {
    inline static constexpr int unified_k = 4;
    std::size_t source_x_bytes = 0, source_y = 0;
    int source_memory_type = 0;
    void const* source_host = nullptr;
    cuda_device_address_t source_device = 0;
    void* source_array = nullptr;
    std::size_t source_pitch = 0;
    std::size_t destination_x_bytes = 0, destination_y = 0;
    int destination_memory_type = 0;
    void* destination_host = nullptr;
    cuda_device_address_t destination_device = 0;
    void* destination_array = nullptr;
    std::size_t destination_pitch = 0;
    std::size_t width_bytes = 0, height = 0;
};

/** One launch attribute, @c CUlaunchAttribute: its ID, then the driver's 64-byte value union. */
struct cuda_launch_attribute_t {
    int id = 0;
    alignas(8) int value[16] = {};
};

/** @c CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: a kernel that waits on its predecessor
 *  at entry may start while that predecessor drains. */
inline constexpr int cuda_launch_programmatic_serialization_k = 6;

/** One launch's geometry, @c CUlaunchConfig, and the attributes it holds. */
struct cuda_launch_config_t {
    unsigned grid_x = 1, grid_y = 1, grid_z = 1;
    unsigned block_x = 1, block_y = 1, block_z = 1;
    unsigned shared_bytes = 0;
    cuda_stream_handle_t stream = nullptr;
    cuda_launch_attribute_t* attributes = nullptr;
    unsigned attributes_count = 0;
};

/** The driver's @c CUtensorMap: the opaque descriptor of one tensor in global memory that the
 *  Tensor Memory Accelerator copies through, read by a kernel from its parameters. */
struct alignas(64) cuda_tensor_map_t {
    u64_t opaque[16] = {};
};

/** The @c CUtensorMapDataType USearch counts rows in, @c CU_TENSOR_MAP_DATA_TYPE_UINT64. */
inline constexpr int cuda_tensor_map_u64_k = 4;

/** The flags USearch passes: @c CU_STREAM_NON_BLOCKING, @c CU_EVENT_BLOCKING_SYNC,
 *  @c CU_EVENT_DISABLE_TIMING, @c CU_MEMHOSTALLOC_PORTABLE, which @c CU_MEMHOSTREGISTER_PORTABLE
 *  equals, @c CU_MEMHOSTREGISTER_READ_ONLY, @c CU_MEM_ATTACH_GLOBAL and
 *  @c CU_MEM_ALLOC_GRANULARITY_MINIMUM. */
inline constexpr unsigned cuda_stream_non_blocking_k = 1;
inline constexpr unsigned cuda_event_blocking_sync_k = 1;
inline constexpr unsigned cuda_event_disable_timing_k = 2;
inline constexpr unsigned cuda_host_portable_k = 1;
inline constexpr unsigned cuda_host_read_only_k = 8;
inline constexpr unsigned cuda_attach_global_k = 1;
inline constexpr int cuda_granularity_minimum_k = 0;
inline constexpr int cuda_pointer_memory_type_k = 2;
inline constexpr int cuda_pointer_device_ordinal_k = 9;
inline constexpr unsigned cuda_memory_type_device_k = 2;

/** The driver's legacy and per-thread default streams, which no executor adopts. */
inline cuda_stream_handle_t const cuda_stream_legacy_handle_k = reinterpret_cast<cuda_stream_handle_t>(
    std::uintptr_t {0x1});
inline cuda_stream_handle_t const cuda_stream_per_thread_handle_k = reinterpret_cast<cuda_stream_handle_t>(
    std::uintptr_t {0x2});

#pragma endregion Driver ABI

#pragma region cuFile ABI

/** The @c CUfileOpError values USearch tells apart; any other non-zero value is a failure. */
enum cufile_operation_error_t : int {
    cufile_success_k = 0,
    cufile_driver_already_open_k = 5026,
};

/** What every cuFile call answers, @c CUfileError_t: the library's error and the CUDA driver's
 *  beneath it. */
struct cufile_error_t {
    cufile_operation_error_t error;
    int cuda_error;
};

/** A file as cuFile registers it, @c CUfileDescr_t, which USearch fills with a Linux descriptor. */
struct cufile_descriptor_t {
    int type;
    union handle_t {
        native_file_t file;
        void* handle;
    } handle;
    void const* file_system_operations;
};

/** @c CU_FILE_HANDLE_TYPE_OPAQUE_FD, the descriptor type of a Linux file. */
inline constexpr int cufile_handle_type_descriptor_k = 1;

/** A registered file, @c CUfileHandle_t. */
using cufile_handle_t = void*;

#pragma endregion cuFile ABI

/**
 *  @brief The cuFile entry points USearch calls, resolved from @c libcufile once per process.
 *
 *  Every entry is null where the library is absent or lacks any of them, which leaves every load
 *  on its host path.
 */
struct cufile_api_t {
    cufile_error_t (*driver_open)() = nullptr;
    cufile_error_t (*handle_register)(cufile_handle_t*, cufile_descriptor_t*) = nullptr;
    void (*handle_deregister)(cufile_handle_t) = nullptr;
    cufile_error_t (*buffer_register)(void const*, std::size_t, int) = nullptr;
    cufile_error_t (*buffer_deregister)(void const*) = nullptr;
    std::ptrdiff_t (*read)(cufile_handle_t, void*, std::size_t, std::int64_t, std::int64_t) = nullptr;

    /** Whether the library loaded with every entry resolved. */
    explicit operator bool() const noexcept { return read != nullptr; }

    /** Opens the library and resolves every entry, or answers the empty table. The library stays
     *  open for the life of the process, as the table points into it. */
    static cufile_api_t load() noexcept {
        shared_library_t const library = shared_library_t::open("libcufile.so.0");
        if (!library) return {};
        cufile_api_t api;
        bool const resolved = //
            library.resolve("cuFileDriverOpen", api.driver_open) &&
            library.resolve("cuFileHandleRegister", api.handle_register) &&
            library.resolve("cuFileHandleDeregister", api.handle_deregister) &&
            library.resolve("cuFileBufRegister", api.buffer_register) &&
            library.resolve("cuFileBufDeregister", api.buffer_deregister) && library.resolve("cuFileRead", api.read);
        return resolved ? api : cufile_api_t {};
    }

    /** Opens the process-wide driver, or finds it opened by the host program. */
    bool open_driver() const noexcept {
        cufile_operation_error_t const status = driver_open().error;
        return status == cufile_success_k || status == cufile_driver_already_open_k;
    }
};

#pragma region Shared VRAM Driver

/** What the driver calls in stream order once the work queued before it finished, with that work's
 *  status and the pointer given beside it; it must make no driver call. */
using cuda_stream_callback_t = void (*)(cuda_stream_handle_t, cuda_result_t, void*);

/**
 *  @brief The driver entry points every engine calls, resolved from @c libcuda once per process.
 *
 *  Every entry is null when the driver is absent or lacks any of them, which leaves NVIDIA with no
 *  devices; each spells the prototype of the exported symbol it is resolved by, the @c _v2 one
 *  where @c <cuda.h> maps the name onto it. An engine's optional entries resolve apart from these,
 *  so a driver lacking one keeps this table whole.
 */
struct cuda_api_t {
    cuda_result_t (*init)(unsigned) = nullptr;
    cuda_result_t (*get_device_count)(int*) = nullptr;
    cuda_result_t (*get_device)(int*, int) = nullptr;
    cuda_result_t (*get_device_attribute)(int*, cuda_device_attribute_t, int) = nullptr;
    cuda_result_t (*get_device_name)(char*, int, int) = nullptr;
    cuda_result_t (*get_pci_bus_id)(char*, int, int) = nullptr;
    cuda_result_t (*get_device_memory)(std::size_t*, int) = nullptr;
    cuda_result_t (*can_access_peer)(int*, int, int) = nullptr;
    cuda_result_t (*get_primary_context_state)(int, unsigned*, int*) = nullptr;
    cuda_result_t (*retain_primary_context)(cuda_context_handle_t*, int) = nullptr;
    cuda_result_t (*release_primary_context)(int) = nullptr;
    cuda_result_t (*get_current_context)(cuda_context_handle_t*) = nullptr;
    cuda_result_t (*set_current_context)(cuda_context_handle_t) = nullptr;
    cuda_result_t (*pointer_attribute)(void*, int, cuda_device_address_t) = nullptr;
    cuda_result_t (*allocate_async)(cuda_device_address_t*, std::size_t, cuda_stream_handle_t) = nullptr;
    cuda_result_t (*free_async)(cuda_device_address_t, cuda_stream_handle_t) = nullptr;
    cuda_result_t (*allocate_managed)(cuda_device_address_t*, std::size_t, unsigned) = nullptr;
    cuda_result_t (*allocate)(cuda_device_address_t*, std::size_t) = nullptr;
    cuda_result_t (*memory_advise)(cuda_device_address_t, std::size_t, cuda_memory_advice_t,
                                   cuda_memory_location_t) = nullptr;
    cuda_result_t (*free)(cuda_device_address_t) = nullptr;
    cuda_result_t (*allocate_host)(void**, std::size_t, unsigned) = nullptr;
    cuda_result_t (*free_host)(void*) = nullptr;
    cuda_result_t (*register_host)(void const*, std::size_t, unsigned) = nullptr;
    cuda_result_t (*unregister_host)(void const*) = nullptr;
    cuda_result_t (*copy)(cuda_device_address_t, cuda_device_address_t, std::size_t) = nullptr;
    cuda_result_t (*copy_async)(cuda_device_address_t, cuda_device_address_t, std::size_t,
                                cuda_stream_handle_t) = nullptr;
    cuda_result_t (*copy_2d_async)(cuda_copy_2d_t const*, cuda_stream_handle_t) = nullptr;
    cuda_result_t (*fill)(cuda_device_address_t, unsigned char, std::size_t) = nullptr;
    cuda_result_t (*fill_async)(cuda_device_address_t, unsigned char, std::size_t, cuda_stream_handle_t) = nullptr;
    cuda_result_t (*fill_words_async)(cuda_device_address_t, unsigned, std::size_t, cuda_stream_handle_t) = nullptr;
    cuda_result_t (*stream_create)(cuda_stream_handle_t*, unsigned) = nullptr;
    cuda_result_t (*stream_destroy)(cuda_stream_handle_t) = nullptr;
    cuda_result_t (*stream_synchronize)(cuda_stream_handle_t) = nullptr;
    cuda_result_t (*stream_query)(cuda_stream_handle_t) = nullptr;
    cuda_result_t (*stream_get_context)(cuda_stream_handle_t, cuda_context_handle_t*) = nullptr;
    cuda_result_t (*stream_wait_event)(cuda_stream_handle_t, cuda_event_handle_t, unsigned) = nullptr;
    cuda_result_t (*stream_add_callback)(cuda_stream_handle_t, cuda_stream_callback_t, void*, unsigned) = nullptr;
    cuda_result_t (*event_create)(cuda_event_handle_t*, unsigned) = nullptr;
    cuda_result_t (*event_record)(cuda_event_handle_t, cuda_stream_handle_t) = nullptr;
    cuda_result_t (*event_query)(cuda_event_handle_t) = nullptr;
    cuda_result_t (*event_synchronize)(cuda_event_handle_t) = nullptr;
    cuda_result_t (*event_destroy)(cuda_event_handle_t) = nullptr;
    cuda_result_t (*module_load_data)(cuda_module_handle_t*, void const*) = nullptr;
    cuda_result_t (*module_unload)(cuda_module_handle_t) = nullptr;
    cuda_result_t (*module_get_function)(cuda_function_handle_t*, cuda_module_handle_t,
                                         char const*) = nullptr; // vendor-boundary
    cuda_result_t (*function_get_attribute)(int*, int, cuda_function_handle_t) = nullptr;
    cuda_result_t (*function_set_attribute)(cuda_function_handle_t, int, int) = nullptr;
    cuda_result_t (*launch_kernel)(cuda_launch_config_t const*, cuda_function_handle_t, void**, void**) = nullptr;

    /** Each device's primary context by ordinal, null until @ref retain_device opens it, then kept
     *  as long as the driver is; read through @ref cuda_primary_context. */
    cuda_context_handle_t primary_contexts[gpu_devices_capacity_k] = {};

    /** The memory domain nearest each listed device, where its pinned host bytes go, or
     *  @c no_memory_domain_k where none is known. */
    fu_memory_domain_id_t memory_domains[gpu_devices_capacity_k] = {};

    /** Whether the driver loaded and initialized with every entry resolved. */
    explicit operator bool() const noexcept { return launch_kernel != nullptr; }

    /** Opens device @p ordinal to this process by retaining its primary context the first time any
     *  executor or class probe names it, so a process holds memory only on the devices it uses. */
    cuda_result_t retain_device(int ordinal) noexcept {
        if (!*this) return cuda_error_not_initialized_k;
        if (ordinal < 0 || static_cast<std::size_t>(ordinal) >= gpu_devices_capacity_k)
            return cuda_error_invalid_device_k;
        fu::standard_atomic_ref<cuda_context_handle_t> const primary(primary_contexts[ordinal]);
        if (primary.load(std::memory_order_acquire)) return cuda_success_k;
        int device = 0;
        cuda_context_handle_t retained = nullptr;
        if (cuda_result_t const named = get_device(&device, ordinal); named != cuda_success_k) return named;
        if (cuda_result_t const opened = retain_primary_context(&retained, device); opened != cuda_success_k)
            return opened;
        // A racing first call stored the same context, so the later retain goes back.
        if (primary.exchange(retained, std::memory_order_acq_rel)) release_primary_context(device);
        return cuda_success_k;
    }

    /** Opens the driver, resolves every entry and initializes it, or answers the empty table. The
     *  library stays open for the life of the process, as the table points into it. */
    static cuda_api_t load() noexcept {
        // Each system names the driver its own way, and opening another's name merely fails.
        shared_library_t library;
        for (char const* name : {"libcuda.so.1", "nvcuda.dll"}) // vendor-boundary
            if ((library = shared_library_t::open(name))) break;
        if (!library) return {};
        cuda_api_t api;
        bool const resolved = //
            library.resolve("cuInit", api.init) && library.resolve("cuDeviceGetCount", api.get_device_count) &&
            library.resolve("cuDeviceGet", api.get_device) &&
            library.resolve("cuDeviceGetAttribute", api.get_device_attribute) &&
            library.resolve("cuDeviceGetName", api.get_device_name) &&
            library.resolve("cuDeviceGetPCIBusId", api.get_pci_bus_id) &&
            library.resolve("cuDeviceTotalMem_v2", api.get_device_memory) &&
            library.resolve("cuDeviceCanAccessPeer", api.can_access_peer) &&
            library.resolve("cuDevicePrimaryCtxGetState", api.get_primary_context_state) &&
            library.resolve("cuDevicePrimaryCtxRetain", api.retain_primary_context) &&
            library.resolve("cuDevicePrimaryCtxRelease_v2", api.release_primary_context) &&
            library.resolve("cuCtxGetCurrent", api.get_current_context) &&
            library.resolve("cuCtxSetCurrent", api.set_current_context) &&
            library.resolve("cuPointerGetAttribute", api.pointer_attribute) &&
            library.resolve("cuMemAllocAsync", api.allocate_async) &&
            library.resolve("cuMemFreeAsync", api.free_async) &&
            library.resolve("cuMemAllocManaged", api.allocate_managed) &&
            library.resolve("cuMemAlloc_v2", api.allocate) && library.resolve("cuMemAdvise_v2", api.memory_advise) &&
            library.resolve("cuMemFree_v2", api.free) && library.resolve("cuMemHostAlloc", api.allocate_host) &&
            library.resolve("cuMemFreeHost", api.free_host) &&
            library.resolve("cuMemHostRegister_v2", api.register_host) &&
            library.resolve("cuMemHostUnregister", api.unregister_host) && library.resolve("cuMemcpy", api.copy) &&
            library.resolve("cuMemcpyAsync", api.copy_async) &&
            library.resolve("cuMemcpy2DAsync_v2", api.copy_2d_async) && library.resolve("cuMemsetD8_v2", api.fill) &&
            library.resolve("cuMemsetD8Async", api.fill_async) &&
            library.resolve("cuMemsetD32Async", api.fill_words_async) &&
            library.resolve("cuStreamCreate", api.stream_create) &&
            library.resolve("cuStreamDestroy_v2", api.stream_destroy) &&
            library.resolve("cuStreamSynchronize", api.stream_synchronize) &&
            library.resolve("cuStreamQuery", api.stream_query) &&
            library.resolve("cuStreamGetCtx", api.stream_get_context) &&
            library.resolve("cuStreamWaitEvent", api.stream_wait_event) &&
            library.resolve("cuStreamAddCallback", api.stream_add_callback) &&
            library.resolve("cuEventCreate", api.event_create) && library.resolve("cuEventRecord", api.event_record) &&
            library.resolve("cuEventQuery", api.event_query) &&
            library.resolve("cuEventSynchronize", api.event_synchronize) &&
            library.resolve("cuEventDestroy_v2", api.event_destroy) &&
            library.resolve("cuModuleLoadData", api.module_load_data) &&
            library.resolve("cuModuleUnload", api.module_unload) &&
            library.resolve("cuModuleGetFunction", api.module_get_function) &&
            library.resolve("cuFuncGetAttribute", api.function_get_attribute) &&
            library.resolve("cuFuncSetAttribute", api.function_set_attribute) &&
            library.resolve("cuLaunchKernelEx", api.launch_kernel);
        // A driver without a usable GPU fails its initialization, which lists no devices either.
        if (!resolved || api.init(0) != cuda_success_k) return {};
        int devices_count = 0;
        if (api.get_device_count(&devices_count) != cuda_success_k) return {};
        for (int ordinal = 0; ordinal != devices_count && static_cast<std::size_t>(ordinal) != gpu_devices_capacity_k;
             ++ordinal) {
            int device = 0;
            api.memory_domains[ordinal] = no_memory_domain_k;
            if (api.get_device(&device, ordinal) != cuda_success_k) continue;
            // A bus that names no memory domain leaves the device's pinned bytes on the heap.
            char bus_id[32] = {};
            [[maybe_unused]] cuda_result_t const named = api.get_pci_bus_id(bus_id, sizeof(bus_id), device);
            api.memory_domains[ordinal] = memory_domain_of_pci(bus_id);
        }
        return api;
    }
};

/** The primary context of device @p ordinal, or null where @ref cuda_api_t::retain_device never
 *  opened it. */
inline cuda_context_handle_t cuda_primary_context(cuda_api_t const& api, std::size_t ordinal) noexcept {
    if (ordinal >= gpu_devices_capacity_k) return nullptr;
    return fu::standard_atomic_ref<cuda_context_handle_t const>(api.primary_contexts[ordinal])
        .load(std::memory_order_acquire);
}

/** Makes the primary context of device @p ordinal, which @ref cuda_api_t::retain_device opened,
 *  current on the calling thread: the driver twin of selecting a device, which every stream,
 *  allocation and launch after it runs on. Every entry asks again, as a caller may have switched
 *  to another device since. */
inline cuda_result_t cuda_set_device(cuda_api_t const& api, int ordinal) noexcept {
    if (!api) return cuda_error_not_initialized_k;
    cuda_context_handle_t const primary = ordinal < 0 ? nullptr
                                                      : cuda_primary_context(api, static_cast<std::size_t>(ordinal));
    if (!primary) return cuda_error_invalid_device_k;
    return api.set_current_context(primary);
}

/** The context the calling thread had current, none included, which is current again once this
 *  dies, so a call may select its own devices without moving its caller off theirs. */
class cuda_caller_context_t {
  public:
    explicit cuda_caller_context_t(cuda_api_t const& api) noexcept
        : api_(api && api.get_current_context(&context_) == cuda_success_k ? &api : nullptr) {}
    cuda_caller_context_t(cuda_caller_context_t const&) = delete;
    cuda_caller_context_t& operator=(cuda_caller_context_t const&) = delete;
    ~cuda_caller_context_t() noexcept {
        if (api_) api_->set_current_context(context_);
    }

  private:
    cuda_context_handle_t context_ = nullptr;
    cuda_api_t const* api_;
};

/** One device's ordering identity: the name of a stream somebody else keeps alive, or of the
 *  device's null legacy stream. Copyable, as it owns nothing. */
struct cuda_stream_t {

    /**
     *  @brief Checks that @p handle, a caller's stream, may be adopted as the stream of device
     *      @p ordinal, without taking the stream or opening a device the caller left closed.
     *
     *  @par Statuses:
     *  - @c device_k There is no driver, or the device could not be opened.
     *  - @c invalid_argument_k The @p handle is null or a default stream.
     *  - @c config_mismatch_k The driver knows no such stream, or it sits off the primary context
     *    of @p ordinal.
     */
    static status_t adoptable(cuda_api_t& api, std::size_t ordinal, void* handle) noexcept {
        if (!api) return {status_code_t::device_k, "No CUDA driver"};
        auto const stream = static_cast<cuda_stream_handle_t>(handle);
        if (!stream || stream == cuda_stream_legacy_handle_k || stream == cuda_stream_per_thread_handle_k)
            return {status_code_t::invalid_argument_k, "A default stream cannot be adopted"};
        cuda_context_handle_t context = nullptr;
        if (api.stream_get_context(stream, &context) != cuda_success_k)
            return {status_code_t::config_mismatch_k, "The driver knows no such stream"};
        int device = 0, open = 0;
        unsigned flags = 0;
        if (ordinal >= gpu_devices_capacity_k || api.get_device(&device, static_cast<int>(ordinal)) != cuda_success_k ||
            api.get_primary_context_state(device, &flags, &open) != cuda_success_k ||
            (open && api.retain_device(static_cast<int>(ordinal)) != cuda_success_k))
            return {status_code_t::device_k, "Device selection failed"};
        // A closed primary context holds no stream
        if (!open || context != cuda_primary_context(api, ordinal))
            return {status_code_t::config_mismatch_k, "A stream sits off its device's primary context"};
        return {};
    }

    cuda_stream_t() noexcept = default;
    explicit cuda_stream_t(cuda_api_t const& api, cuda_stream_handle_t handle) noexcept : api_(&api), handle_(handle) {}

    /** The driver table every call on this stream goes through. */
    cuda_api_t const& api() const noexcept { return *api_; }

    operator cuda_stream_handle_t() const noexcept { return handle_; }

  private:
    cuda_api_t const* api_ = nullptr;
    cuda_stream_handle_t handle_ = nullptr;
};

/** A non-blocking stream an executor opened, destroyed when it dies, after its record drained it;
 *  move-only, so that happens once. */
struct cuda_opened_stream_t {

    /**
     *  @brief Opens a non-blocking stream in the current context.
     *
     *  @par Statuses:
     *  - @c device_k The driver refused the stream.
     */
    static expected<cuda_opened_stream_t> open(cuda_api_t const& api) noexcept {
        cuda_stream_handle_t handle = nullptr;
        if (!api || api.stream_create(&handle, cuda_stream_non_blocking_k) != cuda_success_k)
            return {{}, {status_code_t::device_k, "Driver refused a stream"}};
        cuda_opened_stream_t opened;
        opened.stream_ = cuda_stream_t {api, handle};
        return {std::move(opened), status_code_t::success_k};
    }

    cuda_opened_stream_t() noexcept = default;
    cuda_opened_stream_t(cuda_opened_stream_t&& other) noexcept : stream_(std::exchange(other.stream_, {})) {}
    cuda_opened_stream_t(cuda_opened_stream_t const&) = delete;
    cuda_opened_stream_t& operator=(cuda_opened_stream_t const&) = delete;
    ~cuda_opened_stream_t() noexcept {
        if (stream_) stream_.api().stream_destroy(stream_);
    }

    /** The name work is queued by, good while this owner lives. */
    explicit operator cuda_stream_t() const noexcept { return stream_; }

  private:
    cuda_stream_t stream_;
};

/** Owned event, born in the current context, marking a point on a stream that the host polls or
 *  awaits. It blocks on sync, so a drain sleeps instead of spinning a core, and destroying it
 *  never waits for the work it marked. */
struct cuda_event_t {

    /** An empty event, which records nothing. */
    cuda_event_t() noexcept = default;

    explicit cuda_event_t(cuda_api_t const& api) noexcept : api_(&api) {
        if (api) api.event_create(&handle_, cuda_event_blocking_sync_k | cuda_event_disable_timing_k);
    }
    cuda_event_t(cuda_event_t&& other) noexcept : api_(other.api_), handle_(std::exchange(other.handle_, nullptr)) {}
    cuda_event_t& operator=(cuda_event_t&& other) noexcept {
        std::swap(api_, other.api_), std::swap(handle_, other.handle_);
        return *this;
    }
    cuda_event_t(cuda_event_t const&) = delete;
    cuda_event_t& operator=(cuda_event_t const&) = delete;
    ~cuda_event_t() noexcept {
        if (handle_) api_->event_destroy(handle_);
    }

    operator cuda_event_handle_t() const noexcept { return handle_; }

    /**
     *  @brief Marks everything queued on @p stream so far, which @ref finished and @ref wait
     *      then await in order.
     *
     *  @par Statuses:
     *  - @c device_k The event was never created.
     */
    status_t record(cuda_stream_handle_t stream) noexcept {
        if (!handle_ || api_->event_record(handle_, stream) != cuda_success_k)
            return {status_code_t::device_k, "The event recorded nothing"};
        return {};
    }

    /**
     *  @brief Polls the recorded work without blocking; nothing recorded has nothing to run.
     *
     *  @par Statuses:
     *  - @c deferred_k The recorded work still runs.
     *  - @c device_k The event was never created.
     */
    status_t finished() const noexcept {
        if (!handle_) return {status_code_t::device_k, "The event was never created"};
        cuda_result_t const queried = api_->event_query(handle_);
        if (queried == cuda_error_not_ready_k) return {status_code_t::deferred_k};
        if (queried != cuda_success_k) return {status_code_t::device_k, "The device failed the recorded work"};
        return {};
    }

    /**
     *  @brief Sleeps until the recorded work finishes and answers whether the device finished it.
     *
     *  @par Statuses:
     *  - @c device_k The event was never created.
     */
    status_t wait() noexcept {
        if (!handle_ || api_->event_synchronize(handle_) != cuda_success_k)
            return {status_code_t::device_k, "The device failed the recorded work"};
        return {};
    }

  private:
    cuda_api_t const* api_ = nullptr;
    cuda_event_handle_t handle_ = nullptr;
};

/** One fatbin loaded into one GPU's primary context and unloaded with this owner, both keeping
 *  the caller's current context; kernels are found by name. */
struct cuda_module_t {
    using function_t = cuda_function_handle_t;

    cuda_module_t() noexcept = default;
    cuda_module_t(cuda_module_t&& other) noexcept
        : api_(other.api_), handle_(std::exchange(other.handle_, nullptr)), device_(other.device_) {}
    cuda_module_t& operator=(cuda_module_t&& other) noexcept {
        std::swap(api_, other.api_), std::swap(handle_, other.handle_), std::swap(device_, other.device_);
        return *this;
    }
    cuda_module_t(cuda_module_t const&) = delete;
    cuda_module_t& operator=(cuda_module_t const&) = delete;
    ~cuda_module_t() noexcept {
        if (!handle_) return;
        cuda_caller_context_t const caller {*api_};
        if (cuda_set_device(*api_, device_) == cuda_success_k) api_->module_unload(handle_);
    }

    /**
     *  @brief Loads @p fatbin onto device @p device through @p api, binding it first, since
     *      a module loads into the current context; the driver picks the cubin matching the
     *      device, or JIT-compiles its PTX.
     *
     *  @par Statuses:
     *  - @c device_k The @p fatbin is empty, or the driver refused it.
     */
    static expected<cuda_module_t> load(cuda_api_t const& api, int device, bytes_view_t fatbin) noexcept {
        cuda_module_t module;
        module.api_ = &api;
        module.device_ = device;
        cuda_caller_context_t const caller {api};
        if (fatbin.empty() || cuda_set_device(api, device) != cuda_success_k ||
            api.module_load_data(&module.handle_, fatbin.data()) != cuda_success_k)
            return {{}, {status_code_t::device_k, "The driver refused a fatbin"}};
        return {std::move(module), status_code_t::success_k};
    }

    /** The driver table the fatbin was loaded through, which launches of its kernels go through. */
    cuda_api_t const& api() const noexcept { return *api_; }

    /** The kernel exported as @p name, or null when the fatbin has none. */
    function_t function(char const* name) const noexcept { // vendor-boundary
        function_t function = nullptr;
        return handle_ && api_->module_get_function(&function, handle_, name) == cuda_success_k ? function : nullptr;
    }

  private:
    cuda_api_t const* api_ = nullptr;
    cuda_module_handle_t handle_ = nullptr;
    int device_ = 0;
};

#pragma endregion Shared VRAM Driver

/**
 *  @brief USearch's optional NVIDIA entries beyond @c cuda_api_t: virtual memory and the Tensor
 *      Memory Accelerator's encoder from @c libcuda, and cuFile from its own library.
 *
 *  They resolve apart from the shared table, so a driver lacking one keeps it whole; USearch then
 *  lists no NVIDIA devices, as its storage reserves virtual memory, except for the encoder, which
 *  only the Blackwell row gathers use, and cuFile, which only device loads use.
 */
struct cuda_extensions_t {
    cuda_result_t (*memory_granularity)(std::size_t*, cuda_allocation_properties_t const*, int) = nullptr;
    cuda_result_t (*memory_address_reserve)(cuda_device_address_t*, std::size_t, std::size_t, cuda_device_address_t,
                                            unsigned long long) = nullptr;
    cuda_result_t (*memory_address_free)(cuda_device_address_t, std::size_t) = nullptr;
    cuda_result_t (*memory_create)(unsigned long long*, std::size_t, cuda_allocation_properties_t const*,
                                   unsigned long long) = nullptr;
    cuda_result_t (*memory_release)(unsigned long long) = nullptr;
    cuda_result_t (*memory_map)(cuda_device_address_t, std::size_t, std::size_t, unsigned long long,
                                unsigned long long) = nullptr;
    cuda_result_t (*memory_unmap)(cuda_device_address_t, std::size_t) = nullptr;
    cuda_result_t (*memory_set_access)(cuda_device_address_t, std::size_t, cuda_access_descriptor_t const*,
                                       std::size_t) = nullptr;

    /** Resolved apart from the rest, so a driver lacking it loses only the row gathers. */
    cuda_result_t (*encode_tensor_map_tiled)(cuda_tensor_map_t*, int, u32_t, void*, u64_t const*, u64_t const*,
                                             u32_t const*, u32_t const*, int, int, int, int) = nullptr;

    /** cuFile's entries, opened beside the driver, which stay null without the library. */
    cufile_api_t cufile;

    /** Whether every entry but the encoder and cuFile resolved. */
    explicit operator bool() const noexcept { return memory_set_access != nullptr; }

    /** Resolves every entry from the driver, leaving the table empty where one is missing, and
     *  the encoder and cuFile each on their own. */
    static cuda_extensions_t load() noexcept {
        shared_library_t library;
        for (char const* name : {"libcuda.so.1", "nvcuda.dll"})
            if ((library = shared_library_t::open(name))) break;
        if (!library) return {};
        cuda_extensions_t extensions;
        bool const resolved = //
            library.resolve("cuMemGetAllocationGranularity", extensions.memory_granularity) &&
            library.resolve("cuMemAddressReserve", extensions.memory_address_reserve) &&
            library.resolve("cuMemAddressFree", extensions.memory_address_free) &&
            library.resolve("cuMemCreate", extensions.memory_create) &&
            library.resolve("cuMemRelease", extensions.memory_release) &&
            library.resolve("cuMemMap", extensions.memory_map) &&
            library.resolve("cuMemUnmap", extensions.memory_unmap) &&
            library.resolve("cuMemSetAccess", extensions.memory_set_access);
        if (!resolved) extensions = {};
        library.resolve("cuTensorMapEncodeTiled", extensions.encode_tensor_map_tiled);
        extensions.cufile = cufile_api_t::load();
        return extensions;
    }
};

/** The driver's integer spelling of a pointer, which unified addressing shares with the host. */
inline cuda_device_address_t cuda_address(void const* pointer) noexcept {
    return static_cast<cuda_device_address_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

/** Copies @p bytes from @p source to @p destination and waits, any direction unified addressing
 *  tells apart. */
inline cuda_result_t cuda_copy(cuda_api_t const& api, void* destination, void const* source,
                               std::size_t bytes) noexcept {
    return api ? api.copy(cuda_address(destination), cuda_address(source), bytes) : cuda_error_not_initialized_k;
}

/** The ordinal of the device whose memory holds @p pointer, or -1 for host memory, pinned or not,
 *  which unified addressing tells apart through the driver. */
inline int cuda_device_of(cuda_api_t const& api, void const* pointer) noexcept {
    unsigned memory_type = 0;
    int ordinal = -1;
    if (!api || !pointer ||
        api.pointer_attribute(&memory_type, cuda_pointer_memory_type_k, cuda_address(pointer)) != cuda_success_k ||
        memory_type != cuda_memory_type_device_k ||
        api.pointer_attribute(&ordinal, cuda_pointer_device_ordinal_k, cuda_address(pointer)) != cuda_success_k)
        return -1;
    return ordinal;
}

/** Queues the copy of @p bytes from @p source to @p destination on @p stream. */
inline cuda_result_t cuda_copy_async(cuda_api_t const& api, void* destination, void const* source, std::size_t bytes,
                                     cuda_stream_handle_t stream) noexcept {
    return api ? api.copy_async(cuda_address(destination), cuda_address(source), bytes, stream)
               : cuda_error_not_initialized_k;
}

/** Queues the copy of @p height rows of @p width bytes on @p stream, each row starting a pitch
 *  past the last on either side. */
inline cuda_result_t cuda_copy_2d_async(cuda_api_t const& api, void* destination, std::size_t destination_pitch,
                                        void const* source, std::size_t source_pitch, std::size_t width,
                                        std::size_t height, cuda_stream_handle_t stream) noexcept {
    if (!api) return cuda_error_not_initialized_k;
    cuda_copy_2d_t copy;
    copy.source_memory_type = cuda_copy_2d_t::unified_k;
    copy.source_device = cuda_address(source);
    copy.source_pitch = source_pitch;
    copy.destination_memory_type = cuda_copy_2d_t::unified_k;
    copy.destination_device = cuda_address(destination);
    copy.destination_pitch = destination_pitch;
    copy.width_bytes = width;
    copy.height = height;
    return api.copy_2d_async(&copy, stream);
}

/** Queues setting @p bytes at @p destination to @p value on @p stream. */
inline cuda_result_t cuda_fill_async(cuda_api_t const& api, void* destination, u8_t value, std::size_t bytes,
                                     cuda_stream_handle_t stream) noexcept {
    return api ? api.fill_async(cuda_address(destination), value, bytes, stream) : cuda_error_not_initialized_k;
}

/** One GPU's hardware specification - the facts runtime dispatch consults; hardware only,
 *  never derived policy. */
struct cuda_device_specs_t {

    /** The device ordinal every driver call routes through. */
    int ordinal = 0;

    /** Streaming-multiprocessor count - the launch-grid currency. */
    u32_t multiprocessor_count = 0;

    /** Compute-capability major version - the hardware generation, e.g. 9 = Hopper. */
    int compute_major = 0;

    /** Compute-capability minor version - the in-generation revision. */
    int compute_minor = 0;

    /** Lanes of one warp, as the driver reports them. */
    u32_t warp_lanes = 0;

    /** Total device-resident memory in bytes. */
    std::size_t vram_bytes = 0;

    /** Widest dynamic shared memory one block can be granted at launch, on explicit request. */
    std::size_t shared_memory_per_block_bytes = 0;

    /** Shared memory one multiprocessor splits between its resident blocks. */
    std::size_t shared_memory_per_multiprocessor_bytes = 0;

    /** Shared memory the driver keeps from every resident block beside what it asks for. */
    std::size_t reserved_shared_memory_per_block_bytes = 0;

    /** Bytes one block keeps to itself while it holds a whole multiprocessor: the widest grant
     *  within the multiprocessor's share, less the driver's reserve. A device tile is sized by it,
     *  as a CPU tile is by a core's cache. */
    std::size_t cache_bytes_per_core() const noexcept {
        std::size_t const reserve = min_of(reserved_shared_memory_per_block_bytes,
                                           shared_memory_per_multiprocessor_bytes);
        return min_of(shared_memory_per_block_bytes, shared_memory_per_multiprocessor_bytes - reserve);
    }

    /**
     *  @brief Queries the driver for @p ordinal's specification; meaningful only on @c success_k.
     *
     *  @par Statuses:
     *  - @c device_k The @p ordinal is past the device listing.
     */
    static expected<cuda_device_specs_t> query(cuda_api_t const& api, int ordinal) noexcept {
        int device = 0;
        cuda_device_specs_t specs {ordinal};
        int multiprocessors = 0, warp_lanes = 0, shared_memory_per_block = 0, shared_memory_per_multiprocessor = 0,
            reserved_shared_memory_per_block = 0;
        if (!api || api.get_device(&device, ordinal) != cuda_success_k ||
            api.get_device_attribute(&multiprocessors, cuda_attribute_multiprocessor_count_k, device) !=
                cuda_success_k ||
            api.get_device_attribute(&warp_lanes, cuda_attribute_warp_size_k, device) != cuda_success_k ||
            api.get_device_attribute(&specs.compute_major, cuda_attribute_compute_capability_major_k, device) !=
                cuda_success_k ||
            api.get_device_attribute(&specs.compute_minor, cuda_attribute_compute_capability_minor_k, device) !=
                cuda_success_k ||
            api.get_device_attribute(&shared_memory_per_block, cuda_attribute_shared_memory_per_block_optin_k,
                                     device) != cuda_success_k ||
            api.get_device_attribute(&shared_memory_per_multiprocessor,
                                     cuda_attribute_shared_memory_per_multiprocessor_k, device) != cuda_success_k ||
            api.get_device_attribute(&reserved_shared_memory_per_block,
                                     cuda_attribute_reserved_shared_memory_per_block_k, device) != cuda_success_k ||
            api.get_device_memory(&specs.vram_bytes, device) != cuda_success_k)
            return {{ordinal}, status_code_t::device_k};
        specs.multiprocessor_count = static_cast<u32_t>(multiprocessors);
        specs.warp_lanes = static_cast<u32_t>(warp_lanes);
        specs.shared_memory_per_block_bytes = static_cast<std::size_t>(shared_memory_per_block);
        specs.shared_memory_per_multiprocessor_bytes = static_cast<std::size_t>(shared_memory_per_multiprocessor);
        specs.reserved_shared_memory_per_block_bytes = static_cast<std::size_t>(reserved_shared_memory_per_block);
        return {specs, status_code_t::success_k};
    }
};

/** The address space an allocation lives in, in LLVM's sense: who can dereference the pointer and
 *  what transfer path moves its bytes; all three are @c global to device code. */
enum class cuda_address_space_t : u32_t {

    /** Plain device memory; explicit host-device copies required. */
    device_k,

    /** Unified memory; migratable, host- and device-visible. */
    unified_k,

    /** Page-locked host memory; the DMA source & sink for staging. */
    host_pinned_k,
};

/** The device analog of @c std::allocator, with the ordering stream and the target device
 *  bound at construction; @c address_space_k fixes host visibility. */
template <typename allocator_>
concept a_cuda_allocator = requires(allocator_ allocator, typename allocator_::value_type* pointer, std::size_t count) {
    typename allocator_::value_type;
    { allocator_::address_space_k } -> std::convertible_to<cuda_address_space_t>;
    { allocator.allocate(count) } -> std::same_as<typename allocator_::value_type*>;
    { allocator.deallocate(pointer, count) } -> std::same_as<void>;
    { allocator.stream() } -> std::convertible_to<cuda_stream_handle_t>;
    { allocator.device() } -> std::convertible_to<int>;
    { allocator.api() } -> std::same_as<cuda_api_t const&>;
};

/** The flat storage backend contract: a reserve-once / commit-on-demand address range whose base
 *  never moves. Not a refinement of @c a_cuda_allocator, as flat storage never frees mid-life. */
template <typename allocator_>
concept a_cuda_reservable_allocator = requires(allocator_ allocator, std::size_t bytes) {
    typename allocator_::value_type;
    { allocator_::address_space_k } -> std::convertible_to<cuda_address_space_t>;
    { allocator.reserve_range(bytes) } -> std::same_as<status_t>;
    { allocator.commit(bytes) } -> std::same_as<status_t>;
    { allocator.base() } -> std::same_as<typename allocator_::value_type*>;
    { allocator.reserved_bytes() } -> std::same_as<std::size_t>;
    { allocator.committed_bytes() } -> std::same_as<std::size_t>;
    { allocator.release() } -> std::same_as<void>;
    { allocator.device() } -> std::convertible_to<int>;
    { allocator.api() } -> std::same_as<cuda_api_t const&>;
};

/** Virtual-memory flat storage backend: a fixed driver-API address reservation backed by slabs
 *  mapped on demand, host-driven ahead of any kernel; fresh slabs arrive zeroed. */
template <typename value_type_ = byte_t>
struct cuda_virtual_memory_allocator {
    using value_type = value_type_;
    inline static constexpr cuda_address_space_t address_space_k = cuda_address_space_t::device_k;
    template <typename other_>
    struct rebind {
        using other = cuda_virtual_memory_allocator<other_>;
    };

    cuda_api_t const* api_ = nullptr;
    cuda_extensions_t const* extensions_ = nullptr;
    cuda_device_address_t base_ = 0;
    std::size_t virtual_address_bytes_ = 0;

    /** Bytes mapped so far - the one grower advances it with a release, and any thread may read it
     *  through @c committed_bytes with an acquire; @c mutable for the reference. */
    std::size_t mapped_bytes_ = 0;
    std::size_t granularity_ = 0;
    std::size_t slab_bytes_ = 0;
    int device_ = 0;

    /** CUDA ordinals besides the owner that every slab maps for, each able to reach the owner. */
    std::bitset<gpu_devices_capacity_k> peers_;

    cuda_virtual_memory_allocator() = default;

    /** Names the GPU the future reservation pins to, through @p api and the virtual-memory entries
     *  of @p extensions - placement only, no driver call. */
    explicit cuda_virtual_memory_allocator(cuda_api_t const& api, cuda_extensions_t const& extensions,
                                           int device) noexcept
        : api_(&api), extensions_(&extensions), device_(device) {}

    /** Copies the placement only, never a live reservation. */
    cuda_virtual_memory_allocator(cuda_virtual_memory_allocator const& other) noexcept
        : api_(other.api_), extensions_(other.extensions_), device_(other.device_), peers_(other.peers_) {}

    /** Takes over a live reservation, so a table of them relocates without remapping. */
    cuda_virtual_memory_allocator(cuda_virtual_memory_allocator&& other) noexcept
        : api_(other.api_), extensions_(other.extensions_), base_(std::exchange(other.base_, 0)),
          virtual_address_bytes_(std::exchange(other.virtual_address_bytes_, 0)),
          mapped_bytes_(std::exchange(other.mapped_bytes_, 0)), granularity_(other.granularity_),
          slab_bytes_(other.slab_bytes_), device_(other.device_), peers_(other.peers_) {}
    template <typename other_>
    cuda_virtual_memory_allocator(cuda_virtual_memory_allocator<other_> const& other) noexcept
        : api_(other.api_), extensions_(other.extensions_), device_(other.device_), peers_(other.peers_) {}
    cuda_virtual_memory_allocator& operator=(cuda_virtual_memory_allocator const&) = delete;
    ~cuda_virtual_memory_allocator() noexcept { release(); }

    /** Reserves @p virtual_address_bytes of virtual address space on the device named at
     *  construction - no physical memory yet, so the ceiling costs nothing and should be
     *  generous. */
    status_t reserve_range(std::size_t virtual_address_bytes) noexcept {
        if (!api_ || !*api_ || !extensions_ || !*extensions_) return status_code_t::device_k;
        cuda_allocation_properties_t properties = allocation_properties_(device_);
        if (extensions_->memory_granularity(&granularity_, &properties, cuda_granularity_minimum_k) != cuda_success_k)
            return status_code_t::device_k;
        slab_bytes_ = max_of(granularity_, preferred_slab_bytes_k / granularity_ * granularity_);
        virtual_address_bytes_ = fu::round_up_to_multiple(virtual_address_bytes, slab_bytes_);
        if (extensions_->memory_address_reserve(&base_, virtual_address_bytes_, 0, 0, 0) != cuda_success_k)
            return status_code_t::out_of_memory_k;
        return status_code_t::success_k;
    }

    /** Maps every slab for those of @p devices that can reach the owner too, so their kernels and
     *  copies read and write it directly; placement only, named before the first @ref commit. */
    void share_with(std::bitset<gpu_devices_capacity_k> devices) noexcept { peers_ = reachable_(devices); }

    /** Whether kernels and copies on CUDA ordinal @p device reach the mapped slabs. */
    bool shared_with(int device) const noexcept {
        return device == device_ || peers_[static_cast<std::size_t>(device)];
    }

    /**
     *  @brief Maps every slab, those committed already included, for @p devices too, as a sharded
     *      index packing this storage into its own names it. No slab may be committed meanwhile.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k One of @p devices cannot reach the owner; nothing is granted.
     */
    status_t grant(std::bitset<gpu_devices_capacity_k> devices) noexcept {
        if (!api_ || !*api_ || !extensions_ || !*extensions_) return status_code_t::device_k;
        devices[static_cast<std::size_t>(device_)] = false;
        if (reachable_(devices) != devices) return status_code_t::config_mismatch_k;
        std::bitset<gpu_devices_capacity_k> const granted = peers_ | devices;
        if (granted == peers_) return status_code_t::success_k;
        cuda_access_descriptor_t access[gpu_devices_capacity_k];
        std::size_t const readers = access_of_(granted, access);
        for (std::size_t offset = 0, slab = 0; offset != mapped_bytes_; offset += slab) {
            slab = min_of(slab_bytes_, max_of(granularity_, offset));
            if (extensions_->memory_set_access(base_ + offset, slab, access, readers) != cuda_success_k)
                return status_code_t::device_k;
        }
        peers_ = granted;
        return status_code_t::success_k;
    }

    /**
     *  Maps physical slabs until at least @p bytes are usable, for the owner and every peer; never
     *  unmaps early. Each slab is as large as everything mapped before it, from the granularity up
     *  to the preferred slab, so a shard's footprint tracks its rows. Each handle is released right
     *  after mapping, since the mapping alone keeps the memory alive.
     *
     *  @par Statuses:
     *  - @c overflow_k The @p bytes pass the reserved range.
     */
    status_t commit(std::size_t bytes) noexcept {
        if (bytes > virtual_address_bytes_) return status_code_t::overflow_k;
        // A reservation exists only once `reserve_range` found the driver, so the table is complete
        // here.
        cuda_allocation_properties_t properties = allocation_properties_(device_);
        cuda_access_descriptor_t access[gpu_devices_capacity_k];
        std::size_t const readers = access_of_(peers_, access);
        while (mapped_bytes_ < bytes) {
            unsigned long long handle = 0;
            std::size_t const slab = min_of(slab_bytes_, max_of(granularity_, mapped_bytes_));
            if (extensions_->memory_create(&handle, slab, &properties, 0) != cuda_success_k)
                return status_code_t::out_of_memory_k;
            bool const mapped = extensions_->memory_map(base_ + mapped_bytes_, slab, 0, handle, 0) == cuda_success_k &&
                                extensions_->memory_set_access(base_ + mapped_bytes_, slab, access, readers) ==
                                    cuda_success_k;
            extensions_->memory_release(handle);
            if (!mapped) return status_code_t::device_k;
            fu::standard_atomic_ref<std::size_t>(mapped_bytes_).store(mapped_bytes_ + slab, std::memory_order_release);
        }
        return status_code_t::success_k;
    }

    value_type* base() const noexcept { return reinterpret_cast<value_type*>(static_cast<std::uintptr_t>(base_)); }
    std::size_t reserved_bytes() const noexcept { return virtual_address_bytes_; }
    std::size_t committed_bytes() const noexcept {
        return fu::standard_atomic_ref<std::size_t const>(mapped_bytes_).load(std::memory_order_acquire);
    }
    int device() const noexcept { return device_; }
    cuda_api_t const& api() const noexcept { return *api_; }

    /** The optional entries its reservation maps through, which the Tensor Memory Accelerator's
     *  encoder also sits among. */
    cuda_extensions_t const& extensions() const noexcept { return *extensions_; }

    void release() noexcept {
        if (mapped_bytes_) extensions_->memory_unmap(base_, mapped_bytes_);
        if (base_) extensions_->memory_address_free(base_, virtual_address_bytes_);
        base_ = 0, virtual_address_bytes_ = 0, mapped_bytes_ = 0;
    }

  private:

    /** Those of @p devices besides the owner whose kernels and copies can reach its slabs. */
    std::bitset<gpu_devices_capacity_k> reachable_(std::bitset<gpu_devices_capacity_k> devices) const noexcept {
        std::bitset<gpu_devices_capacity_k> reachable;
        int owner = 0;
        if (!api_ || !*api_ || api_->get_device(&owner, device_) != cuda_success_k) return reachable;
        cuda_api_t const& api = *api_;
        for (std::size_t ordinal = 0; ordinal != devices.size(); ++ordinal) {
            int peer = 0, reaches = 0;
            if (!devices[ordinal] || static_cast<int>(ordinal) == device_) continue;
            reachable[ordinal] = api.get_device(&peer, static_cast<int>(ordinal)) == cuda_success_k &&
                                 api.can_access_peer(&reaches, peer, owner) == cuda_success_k && reaches;
        }
        return reachable;
    }

    static cuda_allocation_properties_t allocation_properties_(int device) noexcept {
        cuda_allocation_properties_t properties;
        properties.type = cuda_allocation_properties_t::pinned_k;
        properties.location.type = cuda_memory_location_t::device_k;
        properties.location.id = device;
        return properties;
    }

    /** Writes the owner's read-write access, then each of @p peers', into @p access, and answers
     *  how many it wrote. */
    std::size_t access_of_(std::bitset<gpu_devices_capacity_k> peers,
                           cuda_access_descriptor_t (&access)[gpu_devices_capacity_k]) const noexcept {
        access[0] = {allocation_properties_(device_).location, cuda_access_descriptor_t::read_write_k};
        std::size_t readers = 1;
        for (std::size_t ordinal = 0; ordinal != peers.size(); ++ordinal)
            if (peers[ordinal])
                access[readers++] = {{cuda_memory_location_t::device_k, static_cast<int>(ordinal)},
                                     cuda_access_descriptor_t::read_write_k};
        return readers;
    }
};

/** Unified-memory flat storage backend: one @c cuMemAllocManaged reservation for the whole ceiling,
 *  preferring the device and oversubscribable past VRAM. */
template <typename value_type_ = byte_t>
struct cuda_unified_allocator {
    using value_type = value_type_;
    inline static constexpr cuda_address_space_t address_space_k = cuda_address_space_t::unified_k;
    template <typename other_>
    struct rebind {
        using other = cuda_unified_allocator<other_>;
    };

    cuda_api_t const* api_ = nullptr;
    value_type* base_ = nullptr;
    std::size_t virtual_address_bytes_ = 0;
    std::size_t committed_bytes_ = 0; // ? Released by the one grower, acquired by any reader
    int device_ = 0;

    cuda_unified_allocator() = default;

    /** Names the GPU the future reservation prefers, through @p api - placement only, no driver
     *  call. */
    explicit cuda_unified_allocator(cuda_api_t const& api, int device) noexcept : api_(&api), device_(device) {}

    /** Copies the placement configuration only, never a live reservation. */
    cuda_unified_allocator(cuda_unified_allocator const& other) noexcept : api_(other.api_), device_(other.device_) {}
    template <typename other_>
    cuda_unified_allocator(cuda_unified_allocator<other_> const& other) noexcept
        : api_(other.api_), device_(other.device_) {}
    cuda_unified_allocator& operator=(cuda_unified_allocator const&) = delete;
    ~cuda_unified_allocator() noexcept { release(); }

    /** Reserves @p virtual_address_bytes of unified memory, advised to prefer the device named at
     *  construction and to stay reachable from the host. */
    status_t reserve_range(std::size_t virtual_address_bytes) noexcept {
        virtual_address_bytes_ = virtual_address_bytes;
        cuda_device_address_t base = 0;
        if (!api_ || !*api_) return status_code_t::out_of_memory_k;
        cuda_api_t const& api = *api_;
        if (api.allocate_managed(&base, virtual_address_bytes, cuda_attach_global_k) != cuda_success_k)
            return status_code_t::out_of_memory_k;
        base_ = reinterpret_cast<value_type*>(static_cast<std::uintptr_t>(base));
        api.memory_advise(base, virtual_address_bytes, cuda_advise_preferred_location_k,
                          {cuda_memory_location_t::device_k, device_});
        api.memory_advise(base, virtual_address_bytes, cuda_advise_accessed_by_k, {cuda_memory_location_t::host_k, 0});
        return status_code_t::success_k;
    }

    /**
     *  @brief Zeroes unified pages until at least @p bytes are usable, committing their residency.
     *
     *  @par Statuses:
     *  - @c overflow_k The @p bytes pass the reserved range.
     */
    status_t commit(std::size_t bytes) noexcept {
        if (bytes > virtual_address_bytes_) return status_code_t::overflow_k;
        if (bytes <= committed_bytes_) return status_code_t::success_k;
        // Unified pages arrive unzeroed, unlike slabs; zeroing the fresh range also commits its
        // residency.
        if (api_->fill(cuda_address(reinterpret_cast<byte_t*>(base_) + committed_bytes_), 0,
                       bytes - committed_bytes_) != cuda_success_k)
            return status_code_t::device_k;
        fu::standard_atomic_ref<std::size_t>(committed_bytes_).store(bytes, std::memory_order_release);
        return status_code_t::success_k;
    }

    value_type* base() const noexcept { return base_; }
    std::size_t reserved_bytes() const noexcept { return virtual_address_bytes_; }
    std::size_t committed_bytes() const noexcept {
        return fu::standard_atomic_ref<std::size_t const>(committed_bytes_).load(std::memory_order_acquire);
    }
    int device() const noexcept { return device_; }
    cuda_api_t const& api() const noexcept { return *api_; }

    /** The reservation ceiling: half the host RAM, since unified reservations are real
     *  allocations; only this backend consults the topology. */
    static std::size_t budget_bytes() noexcept { return fu::volume_ram() / 2; }

    void release() noexcept {
        if (base_) api_->free(cuda_address(base_));
        base_ = nullptr, virtual_address_bytes_ = 0, committed_bytes_ = 0;
    }
};

struct cuda_pinned_slots_t;
template <>
struct kernel_tables<cuda_module_t>;

template <typename value_type_>
struct cuda_arena_allocator;

/** Stream-ordered device allocator for transient scratch, riding the executor stream it was built
 *  from, or the null stream when built from the driver table alone; a default-built one rides
 *  none, so it only fills the deleter of an empty owner. */
template <typename value_type_ = byte_t>
struct cuda_device_allocator {
    using value_type = value_type_;
    inline static constexpr cuda_address_space_t address_space_k = cuda_address_space_t::device_k;
    template <typename other_>
    struct rebind {
        using other = cuda_device_allocator<other_>;
    };

    /** A block returns to the pool on the stream that ordered it, so the allocator follows it. */
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::false_type;

    cuda_device_allocator() noexcept = default;

    /** Rides the null stream of the current device through @p api. */
    explicit cuda_device_allocator(cuda_api_t const& api) noexcept : api_(&api) {}

    /** Rides the executor's @p stream on the device it names, pointing at its owner, which never
     *  moves; a template only because that @c stream_t holds a run of this allocator, so it is
     *  declared after it. */
    template <typename stream_type_>
    explicit cuda_device_allocator(stream_type_ const& stream) noexcept
        : api_(&stream.handle.api()), stream_(&stream.handle), device_(static_cast<int>(stream.ordinal)),
          pinned_slots_(stream.memory.pinned_slots.get()), kernel_tables_(stream.kernels) {}

    /** Rides the stream @p carver carves for, placing in that stream's pool what must outlive the
     *  rewinds of its run. */
    template <typename other_>
    explicit cuda_device_allocator(cuda_arena_allocator<other_> const& carver) noexcept
        : api_(&carver.api()), stream_(carver.owner()), device_(carver.device()), pinned_slots_(carver.pinned_slots()),
          kernel_tables_(carver.kernels()) {}
    template <typename other_>
    cuda_device_allocator(cuda_device_allocator<other_> const& other) noexcept
        : api_(other.api_), stream_(other.owner()), device_(other.device()), pinned_slots_(other.pinned_slots()),
          kernel_tables_(other.kernels()) {}

    value_type* allocate(std::size_t count) noexcept {
        cuda_device_address_t pointer = 0;
        return api_ && *api_ && api_->allocate_async(&pointer, count * sizeof(value_type), stream()) == cuda_success_k
                   ? reinterpret_cast<value_type*>(static_cast<std::uintptr_t>(pointer))
                   : nullptr;
    }
    void deallocate(value_type* pointer, std::size_t) noexcept {
        if (pointer) api_->free_async(cuda_address(pointer), stream());
    }

    /** The stream it rides, the null legacy one without an owner. */
    cuda_stream_handle_t stream() const noexcept {
        return stream_ ? static_cast<cuda_stream_handle_t>(*stream_) : nullptr;
    }

    /** The owner of the stream it rides, null for the null legacy one. */
    cuda_stream_t const* owner() const noexcept { return stream_; }
    int device() const noexcept { return device_; }
    cuda_api_t const& api() const noexcept { return *api_; }

    /** The pinned slots of the stream it rides, which a context copies its counters into. */
    cuda_pinned_slots_t* pinned_slots() const noexcept { return pinned_slots_; }

    /** The fatbins the process loaded, which a context launches through. */
    kernel_tables<cuda_module_t>* kernels() const noexcept { return kernel_tables_; }

    /** Whether both free onto one stream of one device. */
    template <typename other_>
    bool operator==(cuda_device_allocator<other_> const& other) const noexcept {
        return api_ == other.api_ && stream_ == other.stream_ && device_ == other.device_;
    }

  private:
    template <typename>
    friend struct cuda_device_allocator;

    cuda_api_t const* api_ = nullptr;
    cuda_stream_t const* stream_ = nullptr;
    int device_ = 0;
    cuda_pinned_slots_t* pinned_slots_ = nullptr;
    kernel_tables<cuda_module_t>* kernel_tables_ = nullptr;
};

/** The byte specialization device storage is placed through. */
using cuda_device_allocator_t = cuda_device_allocator<byte_t>;

/** Allocates device memory that belongs to no stream, so its chunks free after the executor closed,
 *  and which other devices may copy into where the pool behind @ref cuda_device_allocator admits
 *  its own device alone. The owner frees nothing a device may still use. */
template <typename value_type_ = byte_t>
struct cuda_driver_allocator {
    using value_type = value_type_;

    /** The process's driver, which outlives every executor, or null to refuse every request. */
    cuda_api_t const* api = nullptr;

    /** The device's CUDA ordinal, bound for each request and the caller's bound again after. */
    int device = 0;

    /** Where a refused free is reported; null for nowhere. */
    status_t* refused = nullptr;

    value_type_* allocate(std::size_t count) noexcept {
        if (!api) return nullptr;
        cuda_caller_context_t const caller {*api};
        cuda_device_address_t address = {};
        if (cuda_set_device(*api, device) != cuda_success_k ||
            api->allocate(&address, count * sizeof(value_type_)) != cuda_success_k)
            return nullptr;
        return reinterpret_cast<value_type_*>(address);
    }

    void deallocate(value_type_* pointer, std::size_t) noexcept {
        cuda_caller_context_t const caller {*api};
        if ((cuda_set_device(*api, device) != cuda_success_k ||
             api->free(reinterpret_cast<cuda_device_address_t>(pointer)) != cuda_success_k) &&
            refused)
            *refused = {status_code_t::device_k, "The driver refused to free a chunk"};
    }
};

/**
 *  @brief The device twin of @c arena_allocator: carves device bytes from one stream's run.
 *
 *  A spent run opens a wider chunk beside the one it outgrew, which its owner frees once the
 *  stream finished; releasing a carve does nothing, and the run is rewound by whoever owns it,
 *  between calls, so a traversal context carves here only a call's scratch and keeps its own
 *  buffers in the stream's pool. A context wanting pool-backed call scratch names
 *  @ref cuda_device_allocator instead - the allocator type picks the behavior.
 */
template <typename value_type_ = byte_t>
struct cuda_arena_allocator {
    using value_type = value_type_;
    using arena_t = growing_arena<cuda_driver_allocator<>>;
    inline static constexpr cuda_address_space_t address_space_k = cuda_address_space_t::device_k;
    template <typename other_>
    struct rebind {
        using other = cuda_arena_allocator<other_>;
    };

    /** Bound to its run by reference, so a container never trades it for another run's. */
    using propagate_on_container_move_assignment = std::false_type;
    using propagate_on_container_swap = std::false_type;
    using is_always_equal = std::false_type;

    /** Carves from @p arena on the executor's @p stream, which names the device. */
    template <typename stream_type_>
    cuda_arena_allocator(arena_t& arena, stream_type_ const& stream) noexcept
        : arena_(arena), api_(&stream.handle.api()), stream_(&stream.handle), device_(static_cast<int>(stream.ordinal)),
          pinned_slots_(stream.memory.pinned_slots.get()), kernel_tables_(stream.kernels) {}

    /** The rebinding conversion @c std::allocator_traits performs - the identity rides
     *  along, and the run is shared rather than copied. */
    template <typename other_>
    constexpr cuda_arena_allocator(cuda_arena_allocator<other_> const& other) noexcept
        : arena_(other.arena()), api_(&other.api()), stream_(other.owner()), device_(other.device()),
          pinned_slots_(other.pinned_slots()), kernel_tables_(other.kernels()) {}

    value_type* allocate(std::size_t count) noexcept {
        // Host-side pointer arithmetic over device bytes: the carve never touches them.
        return arena_allocator<value_type_, cuda_driver_allocator<>> {arena_}.allocate(count);
    }

    /** A carve is never returned; the run's owner rewinds it between calls. */
    void deallocate(value_type*, std::size_t) noexcept {}

    /** The stream it rides. */
    cuda_stream_handle_t stream() const noexcept { return *stream_; }

    /** The owner of the stream it rides. */
    cuda_stream_t const* owner() const noexcept { return stream_; }
    int device() const noexcept { return device_; }
    cuda_api_t const& api() const noexcept { return *api_; }

    /** The pinned slots of the stream it rides, which a context copies its counters into. */
    cuda_pinned_slots_t* pinned_slots() const noexcept { return pinned_slots_; }

    /** The fatbins the process loaded, which a context launches through. */
    kernel_tables<cuda_module_t>* kernels() const noexcept { return kernel_tables_; }

    /** The run every rebound copy shares. */
    arena_t& arena() const noexcept { return arena_; }
    template <typename other_>
    bool operator==(cuda_arena_allocator<other_> const& other) const noexcept {
        return &arena_ == &other.arena();
    }

  private:
    arena_t& arena_;
    cuda_api_t const* api_ = nullptr;
    cuda_stream_t const* stream_ = nullptr;
    int device_ = 0;
    cuda_pinned_slots_t* pinned_slots_ = nullptr;
    kernel_tables<cuda_module_t>* kernel_tables_ = nullptr;
};

/** The byte specialization a walk carves its scratch through. */
using cuda_arena_allocator_t = cuda_arena_allocator<byte_t>;

/** Page-locked host allocator - the DMA source and sink; pinning is synchronous, the stream is
 *  identity only. Knowing the device, it places its pages on the memory domain nearest the device's
 *  PCIe slot, where the copy engines read them, and page-locks them there; otherwise, or where the
 *  system names no domain, the driver allocates them. */
template <typename value_type_ = byte_t>
struct cuda_pinned_allocator {
    using value_type = value_type_;
    inline static constexpr cuda_address_space_t address_space_k = cuda_address_space_t::host_pinned_k;
    template <typename other_>
    struct rebind {
        using other = cuda_pinned_allocator<other_>;
    };

    /** Pages unpin where they were pinned and return to their domain, so the allocator follows. */
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::false_type;

    cuda_pinned_allocator() noexcept = default;

    /** Pins through @p api for host bounces that ride no stream. */
    explicit cuda_pinned_allocator(cuda_api_t const& api) noexcept : api_(&api) {}

    /** Pins through @p api beside device @p device, for buffers that ride no stream, reporting a
     *  refused free in @p refused. */
    cuda_pinned_allocator(cuda_api_t const& api, int device, status_t* refused = nullptr) noexcept
        : api_(&api), device_(device), memory_domain_(api.memory_domains[device]), refused_(refused) {}

    /** Takes the identity of the executor's @p stream and the device it names. */
    template <typename stream_type_>
    explicit cuda_pinned_allocator(stream_type_ const& stream) noexcept
        : api_(&stream.handle.api()), stream_(&stream.handle), device_(static_cast<int>(stream.ordinal)),
          memory_domain_(stream.handle.api().memory_domains[stream.ordinal]) {}
    template <typename other_>
    cuda_pinned_allocator(cuda_pinned_allocator<other_> const& other) noexcept
        : api_(other.api_), stream_(other.owner()), device_(other.device()), memory_domain_(other.memory_domain_),
          refused_(other.refused_) {}

    value_type* allocate(std::size_t count) noexcept {
        if (!api_ || !*api_) return nullptr;
        std::size_t const bytes = pinned_bytes_(count);
        if (memory_domain_ == no_memory_domain_k) {
            void* pointer = nullptr;
            return api_->allocate_host(&pointer, bytes, cuda_host_portable_k) == cuda_success_k
                       ? static_cast<value_type*>(pointer)
                       : nullptr;
        }
        byte_t* const pointer = forkunion_allocator_t {memory_domain_}.allocate(bytes);
        if (pointer && api_->register_host(pointer, bytes, cuda_host_portable_k) != cuda_success_k)
            return forkunion_allocator_t {memory_domain_}.deallocate(pointer, bytes), nullptr;
        return reinterpret_cast<value_type*>(pointer);
    }
    void deallocate(value_type* pointer, std::size_t count) noexcept {
        if (!pointer) return;
        bool const placed = memory_domain_ != no_memory_domain_k;
        if ((placed ? api_->unregister_host(pointer) : api_->free_host(pointer)) != cuda_success_k) {
            if (refused_) *refused_ = {status_code_t::device_k, "The driver refused to free a chunk"};
            return;
        }
        if (placed)
            forkunion_allocator_t {memory_domain_}.deallocate(reinterpret_cast<byte_t*>(pointer), pinned_bytes_(count));
    }

    /** Page-locks @p bytes the caller owns, like a read-only file mapping, so copies from them run
     *  as DMA; @c unpin releases them before they unmap, which they must not where it fails. */
    static status_t pin(cuda_api_t const& api, bytes_view_t bytes) noexcept {
        if (bytes.empty()) return status_code_t::success_k;
        unsigned const flags = cuda_host_portable_k | cuda_host_read_only_k;
        bool const pinned = api && api.register_host(bytes.data(), bytes.size(), flags) == cuda_success_k;
        return pinned ? status_code_t::success_k : status_code_t::device_k;
    }
    static status_t unpin(cuda_api_t const& api, bytes_view_t bytes) noexcept {
        if (bytes.empty() || api.unregister_host(bytes.data()) == cuda_success_k) return status_code_t::success_k;
        return status_code_t::device_k;
    }

    cuda_stream_handle_t stream() const noexcept {
        return stream_ ? static_cast<cuda_stream_handle_t>(*stream_) : nullptr;
    }

    /** The owner of the stream it names, null where it rides none. */
    cuda_stream_t const* owner() const noexcept { return stream_; }
    int device() const noexcept { return device_; }
    cuda_api_t const& api() const noexcept { return *api_; }

    /** The last free the driver refused, or success where none was or nobody asked to hear. */
    status_t refused() const noexcept { return refused_ ? *refused_ : status_t {}; }

    /** Whether both unpin beside one device and release to one memory domain. */
    template <typename other_>
    bool operator==(cuda_pinned_allocator<other_> const& other) const noexcept {
        return api_ == other.api_ && device_ == other.device_ && memory_domain_ == other.memory_domain_;
    }

  private:
    template <typename>
    friend struct cuda_pinned_allocator;

    cuda_api_t const* api_ = nullptr;
    cuda_stream_t const* stream_ = nullptr;
    int device_ = 0;

    /** Where the pages sit, @c no_memory_domain_k where the driver allocates them. */
    fu_memory_domain_id_t memory_domain_ = no_memory_domain_k;

    /** Where a refused free is reported, or null for nowhere. */
    status_t* refused_ = nullptr;

    /** The bytes @p count values pin: whole pages, since two registrations sharing a page refuse
     *  each other. */
    static std::size_t pinned_bytes_(std::size_t count) noexcept {
        return round_up_to_multiple<std::size_t>(count * sizeof(value_type), fu::ram_page_size());
    }
};

/** The byte specialization a host bounce is pinned through. */
using cuda_pinned_allocator_t = cuda_pinned_allocator<byte_t>;

#pragma region cuFile Reads

/** A mapped file cuFile reads, registered on an @c O_DIRECT descriptor of its own beside the
 *  mapping; empty where cuFile or the file refuses, which keeps a load on its driver copies. */
struct linux_cufile_file_t {

    /** The block a read starts and ends on, as @c O_DIRECT demands. */
    inline static constexpr std::size_t block_bytes_k = 4096;

    linux_cufile_file_t() noexcept = default;
    linux_cufile_file_t(linux_cufile_file_t&& other) noexcept
        : api_(std::exchange(other.api_, nullptr)), handle_(std::exchange(other.handle_, nullptr)),
          file_(std::move(other.file_)) {}
    linux_cufile_file_t& operator=(linux_cufile_file_t&& other) noexcept {
        std::swap(api_, other.api_);
        std::swap(handle_, other.handle_);
        std::swap(file_, other.file_);
        return *this;
    }
    linux_cufile_file_t(linux_cufile_file_t const&) = delete;
    linux_cufile_file_t& operator=(linux_cufile_file_t const&) = delete;
    ~linux_cufile_file_t() noexcept {
        if (handle_) api_->handle_deregister(handle_);
    }

    /** Whether the file is registered. */
    explicit operator bool() const noexcept { return handle_ != nullptr; }

    /** The cuFile entries that registered it. */
    cufile_api_t const& api() const noexcept { return *api_; }

    /** Opens the cuFile driver through @p cufile and registers @p mapping 's file, or answers the
     *  empty file. */
    static linux_cufile_file_t open(cufile_api_t const& cufile, mapped_file_t const& mapping) noexcept {
        linux_cufile_file_t file;
        if (!cufile || !cufile.open_driver()) return file;
        file.file_ = mapping.open_direct();
        if (!file.file_) return file;
        cufile_descriptor_t described {};
        described.type = cufile_handle_type_descriptor_k;
        described.handle.file = file.file_.descriptor();
        if (cufile.handle_register(&file.handle_, &described).error == cufile_success_k) file.api_ = &cufile;
        else file.handle_ = nullptr;
        return file;
    }

    /**
     *  @brief Reads the bytes of @p extent, which sits at @p offset in the file, into the buffer
     *      @p base registered, @p into bytes past it, whole blocks around them; moves @p into past
     *      those blocks and answers where the extent sits.
     *
     *  @par Statuses:
     *  - @c io_k The read ended short.
     */
    expected<bytes_view_t> read(std::size_t offset, std::size_t bytes, byte_t* base, std::size_t& into) const noexcept {
        std::size_t const lead = offset % block_bytes_k, ending = lead + bytes;
        std::size_t const asked = round_up_to_multiple(ending, block_bytes_k);
        std::ptrdiff_t const read_bytes = api_->read(handle_, base, asked, static_cast<std::int64_t>(offset - lead),
                                                     static_cast<std::int64_t>(into));
        // A file ending inside its last block lands short of that block, past every byte asked.
        if (read_bytes < 0 || static_cast<std::size_t>(read_bytes) < ending) return {{}, status_code_t::io_k};
        bytes_view_t const staged {base + into + lead, bytes};
        into += asked;
        return {staged, status_code_t::success_k};
    }

  private:
    cufile_api_t const* api_ = nullptr;
    cufile_handle_t handle_ = nullptr;
    seekable_file_t file_;
};

/** A mapped part a load reads, through cuFile when @c file registered. */
struct cuda_part_source_t {
    linux_cufile_file_t file;
    bytes_view_t part;
};

/** The registered part of @p sources holding @p extent, or null. */
inline cuda_part_source_t const* cufile_holder(std::span<cuda_part_source_t const> sources,
                                               bytes_view_t extent) noexcept {
    for (cuda_part_source_t const& source : sources)
        if (source.file && extent.data() >= source.part.data() &&
            extent.data() + extent.size() <= source.part.data() + source.part.size())
            return &source;
    return nullptr;
}

/** Whether cuFile registered a staging buffer, so its owner deregisters exactly what took. */
enum class cufile_staging_t {

    /** Not registered: cuFile still reads into it, through its own bounce buffers. */
    unregistered_k,

    /** Registered, and deregistered by its owner as it dies. */
    registered_k,
};

/** Registers the @p bytes of device staging at @p staging with cuFile through @p api, answering
 *  whether the driver took it. */
inline cufile_staging_t cufile_register_staging(cufile_api_t const& api, void const* staging,
                                                std::size_t bytes) noexcept {
    return api.buffer_register(staging, bytes, 0).error == cufile_success_k ? cufile_staging_t::registered_k
                                                                            : cufile_staging_t::unregistered_k;
}

#pragma endregion cuFile Reads

/** Page-locked slots the traversal contexts on one executor stream copy their counters into. Each
 *  context takes one at birth and gives it back at death, so two alive at once never share one, and
 *  pinning, which waits on the device, runs only past the most contexts the stream held alive at
 *  once. A slot given back may still await copies its last owner queued, but every owner rides this
 *  one stream, so those finish before the next owner's, which it reads only once they finished. */
struct cuda_pinned_slots_t {

    /** Bytes one slot holds: a context's telemetry snapshot and its matched count, with room to
     *  spare. */
    inline static constexpr std::size_t slot_bytes_k = 128;

    /** Pins its slots through @p api beside device @p device. */
    cuda_pinned_slots_t(cuda_api_t const& api, int device) noexcept : slots_ {cuda_pinned_allocator_t {api, device}} {}

    /** Hands out a slot, a returned one first; null when pinning more fails. */
    void* take() noexcept {
        std::lock_guard<fu::spin_mutex_t> held {guard_};
        if (!returned_.empty()) return returned_.pop_back();
        if (failed(slots_.reserve_exactly(slot_bytes_k * slots_per_pin_k))) return nullptr;
        return slots_.allocate(slot_bytes_k, slot_bytes_k);
    }

    /** Takes @p slot back for the next context; one the list cannot hold stays pinned until the
     *  stream dies. */
    void give_back(void* slot) noexcept {
        std::lock_guard<fu::spin_mutex_t> held {guard_};
        [[maybe_unused]] status_t const listed = returned_.push_back(slot);
    }

    /** Keeps the pages of every slot allocated for good, as a failed device may still write
     *  them. */
    void abandon() noexcept { fu::standard_atomic_ref<u32_t>(abandoned_).store(1, std::memory_order_relaxed); }

    ~cuda_pinned_slots_t() noexcept {
        if (abandoned_) slots_.abandon();
    }

  private:
    growing_arena<cuda_pinned_allocator_t> slots_;
    growing_buffer<void*> returned_ {global_allocator};

    /** One once @ref abandon was called. */
    u32_t abandoned_ = 0;

    /** Held across a take or a give-back, so contexts born and dying on several threads share
     *  the slots. */
    fu::spin_mutex_t guard_;
};

struct cuda_executor_t;

/** Device memory that one call at a time rewinds and refills, on one device: the NVIDIA alternative
 *  of @ref gpu_arena_t, where the C layer writes a VRAM call's outputs. It belongs to no stream, so
 *  it may outlive the executor that made it, and its owner frees a chunk only once the streams of
 *  that executor finished. */
struct cuda_device_arena_t {

    /** The executor whose streams write it. */
    using executor_t = cuda_executor_t;

    /** Grows on the device the executor's @p stream names; a template only because that
     *  @c stream_t is declared after it. */
    template <typename stream_type_>
    explicit cuda_device_arena_t(stream_type_ const& stream, status_t* refused = nullptr) noexcept
        : memory_(cuda_driver_allocator<> {&stream.handle.api(), static_cast<int>(stream.ordinal), refused}) {}

    /** Carves @p count values on the arena's device, or null when it cannot grow. */
    template <typename value_type_>
    value_type_* allocate(std::size_t count) noexcept {
        std::byte* const carved = memory_.allocate(count * sizeof(value_type_), default_alignment_k);
        if (!oldest_bytes_) oldest_bytes_ = memory_.capacity();
        return reinterpret_cast<value_type_*>(carved);
    }

    /** Whether @p address lies in memory handed out since the last @ref clear. */
    bool contains(void const* address) const noexcept { return memory_.contains(address); }

    /** Bytes the chunks hold, none once released or abandoned. */
    std::size_t capacity() const noexcept { return memory_.capacity(); }

    /** Whether the streams must finish before the next @ref clear, which frees an outgrown
     *  chunk. */
    bool unsettled() const noexcept { return memory_.capacity() != oldest_bytes_; }

    /** What the calling thread has current, which is current again once the answer dies. */
    cuda_caller_context_t caller() const noexcept { return cuda_caller_context_t {*memory_.upstream().api}; }

    /** Makes the arena's device current, or answers @c device_k. */
    status_t bind() const noexcept {
        return cuda_set_device(*memory_.upstream().api, device()) == cuda_success_k ? status_code_t::success_k
                                                                                    : status_code_t::device_k;
    }

    /** Rewinds the arena, so the previous call's outputs die, keeping only its widest chunk. */
    status_t clear() noexcept { return memory_.clear(), oldest_bytes_ = memory_.capacity(), status_t {}; }

    /** Frees every chunk, or answers @c device_k where the driver refused a free. */
    status_t release() noexcept {
        memory_.reset(), oldest_bytes_ = 0;
        status_t const* const refused = memory_.upstream().refused;
        return refused ? *refused : status_t {};
    }

    /** Forgets every chunk, as a failed device may still write them, without asking the driver. */
    void abandon() noexcept { memory_.abandon(), oldest_bytes_ = 0; }

    int device() const noexcept { return memory_.upstream().device; }

  private:
    growing_arena<cuda_driver_allocator<>> memory_;

    /** Bytes of the oldest chunk, outgrown once the arena holds more than them. */
    std::size_t oldest_bytes_ = 0;
};

/** The @c std::unique_ptr deleter holding the allocator and the element count. */
template <typename allocator_>
struct cuda_deleter {
    allocator_ allocator;
    std::size_t count = 0;

    void operator()(typename allocator_::value_type* pointer) noexcept { allocator.deallocate(pointer, count); }
};

/** Owned device or pinned allocation; host code takes @c .get() for views and transfers. */
template <typename value_type_, typename allocator_ = cuda_device_allocator<value_type_>>
using cuda_unique_ptr = std::unique_ptr<value_type_, cuda_deleter<allocator_>>;

/** The @c std::make_unique analog, null on exhaustion; the bytes arrive uninitialized. */
template <typename allocator_>
cuda_unique_ptr<typename allocator_::value_type, allocator_> cuda_make_unique(allocator_ allocator,
                                                                              std::size_t count) noexcept {
    typename allocator_::value_type* pointer = allocator.allocate(count);
    return {pointer, cuda_deleter<allocator_> {allocator, count}};
}

/** One fatbin loaded on one device, and every kernel handle the shards there launch through, laid
 *  out as the speller the load was handed indexes them; the fatbin's address identifies the
 *  table, and the module stays public for the kernels looked up by symbol at their launch. */
struct cuda_kernel_table_t {
    bytes_view_t fatbin;
    int device = 0;
    cuda_module_t module;
    growing_buffer<cuda_function_handle_t> functions {global_allocator};

    /**
     *  @brief Loads @p bytes onto @p on_device through @p api and finds the kernel @p speller names
     *      at every position below its count, null where the fatbin lacks a kernel the speller does
     *      not require to be there.
     *
     *  @par Statuses:
     *  - @c device_k The fatbin is empty or lacks a required kernel, or the driver would
     *    not load it.
     */
    template <typename speller_type_>
    status_t load(cuda_api_t const& api, int on_device, bytes_view_t bytes, speller_type_ const& speller) noexcept {
        auto [loaded, status] = cuda_module_t::load(api, on_device, bytes);
        if (failed(status)) return status;
        if (failed(functions.resize(speller.count()))) return status_code_t::out_of_memory_k;
        fatbin = bytes;
        device = on_device;
        module = std::move(loaded);
        typename speller_type_::symbol_t symbol;
        for (std::size_t position = 0; position != functions.size(); ++position) {
            speller.spell(symbol, position);
            functions[position] = module.function(symbol.text);
            if (!functions[position] && speller.required(position)) return status_code_t::device_k;
        }
        return status_code_t::success_k;
    }
};

/** Every fatbin the process loaded on every NVIDIA device, one table each, loaded at the first ask
 *  and kept for the life of the runtime holding it, so executors on one device share every table
 *  and a verb or a plan may hold one for its life. */
template <>
struct kernel_tables<cuda_module_t> {

    /** Tables one device keeps at most, every fatbin a build embeds having room. */
    inline static constexpr std::size_t device_capacity_k = 64;

    /**
     *  @brief The table of @p fatbin on @p device, loaded through @p speller at the first ask.
     *
     *  A listed table is found without a lock, as launches ask; a load takes the lock, so threads
     *  asking for the same table meanwhile sleep until it ends.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k The table could not be allocated, or the device's list is full.
     *  - @c device_k The fatbin would not load or lacks a required kernel, or the device
     *    lies past what a listing holds.
     */
    template <typename speller_type_>
    expected<cuda_kernel_table_t const*> table_of(cuda_api_t const& api, int device, bytes_view_t fatbin,
                                                  speller_type_ const& speller) noexcept {
        if (device < 0 || static_cast<std::size_t>(device) >= gpu_devices_capacity_k)
            return {nullptr, status_code_t::device_k};
        if (cuda_kernel_table_t const* const listed = find_(device, fatbin)) return {listed, status_code_t::success_k};
        guard_.lock();
        auto [table, status] = load_(api, device, fatbin, speller);
        guard_.unlock();
        return {table, status};
    }

  private:
    /** The listed table of @p fatbin on @p device, or null; the count is read with acquire, so
     *  every table it covers is whole. */
    cuda_kernel_table_t const* find_(int device, bytes_view_t fatbin) noexcept {
        std::size_t& listed = counts_[device];
        std::size_t const count = fu::standard_atomic_ref<std::size_t>(listed).load(std::memory_order_acquire);
        for (std::size_t position = 0; position != count; ++position)
            if (tables_[device][position]->fatbin.data() == fatbin.data()) return tables_[device][position].get();
        return nullptr;
    }

    /** The table of @p fatbin on @p device, loaded through @p speller unless listed meanwhile,
     *  with @c guard_ held; a new one is published by a release of the count. */
    template <typename speller_type_>
    expected<cuda_kernel_table_t const*> load_(cuda_api_t const& api, int device, bytes_view_t fatbin,
                                               speller_type_ const& speller) noexcept {
        if (cuda_kernel_table_t const* const listed = find_(device, fatbin)) return {listed, status_code_t::success_k};
        std::size_t const count = counts_[device];
        if (count == device_capacity_k) return {nullptr, status_code_t::out_of_memory_k};
        allocated_pointer<cuda_kernel_table_t, forkunion_allocator_t> table = allocate_unique<cuda_kernel_table_t>(
            forkunion_allocator_t {});
        if (!table) return {nullptr, status_code_t::out_of_memory_k};
        if (status_t const loaded = table->load(api, device, fatbin, speller); failed(loaded)) return {nullptr, loaded};
        tables_[device][count] = std::move(table);
        fu::standard_atomic_ref<std::size_t>(counts_[device]).store(count + 1, std::memory_order_release);
        return {tables_[device][count].get(), status_code_t::success_k};
    }

    /** Every device's tables, by its vendor ordinal, in load order. */
    allocated_pointer<cuda_kernel_table_t, forkunion_allocator_t> tables_[gpu_devices_capacity_k][device_capacity_k];

    /** How many of each device's tables are whole, grown under @c guard_ and read through the
     *  atomic reference without it. */
    std::size_t counts_[gpu_devices_capacity_k] = {};

    /** Held across a load, so each table loads once. */
    fu::fair_mutex<> guard_;
};

/** A row-major matrix of equal rows as the two-dimensional tensor map the Tensor Memory Accelerator
 *  gathers rows through, four at a time, one window of each per copy. The zeroed record spans no
 *  rows, and kernels reading it gather none. */
struct cuda_rows_map_t {

    /** The driver's descriptor of the matrix. */
    cuda_tensor_map_t tensor_map;

    /** Rows the map spans, which its signed coordinates cap below 2^31; zero without a map. */
    u32_t rows_count = 0;

    /** Bytes of one row a box spans: the whole row, or a leading window of it. */
    u32_t window_bytes = 0;
};

/** Encodes @p rows_count rows of @p row_bytes bytes from @p first_row in eight-byte words, a box
 *  spanning @p window_bytes of one row, unswizzled, reading zeros past a row's end. Answers the
 *  zeroed record where the driver lacks the encoder or refuses the shape; the device it encodes for
 *  must be current. */
inline cuda_rows_map_t cuda_encode_rows_map(cuda_extensions_t const& extensions, void* first_row, u32_t row_bytes,
                                            u32_t rows_count, u32_t window_bytes) noexcept {
    if (!extensions.encode_tensor_map_tiled || !rows_count || row_bytes % 16 || window_bytes % 16) return {};
    cuda_rows_map_t map;
    u64_t const extents[2] = {row_bytes / 8, rows_count}, strides[1] = {row_bytes};
    u32_t const box[2] = {window_bytes / 8, 1}, steps[2] = {1, 1};
    // No interleave, no swizzle, no L2 promotion, and zeros out of bounds.
    if (extensions.encode_tensor_map_tiled(&map.tensor_map, cuda_tensor_map_u64_k, 2, first_row, extents, strides, box,
                                           steps, 0, 0, 0, 0) != cuda_success_k)
        return {};
    map.rows_count = rows_count, map.window_bytes = window_bytes;
    return map;
}

/** Whether a launch waits for its stream predecessor to finish, or may start while it drains. */
enum class cuda_overlap_t : bool { serialized_k, overlapping_k };

/**
 *  @brief Launches @p function over @p blocks of @p threads on @p stream - the only launch path -
 *      passing each argument by address, as the driver takes them.
 *
 *  Each argument must already be the kernel's own type. The kernel's dynamic-shared ceiling rises
 *  first when @p shared_bytes outgrows the window the kernel grants. With @p overlapping the kernel
 *  may start while its predecessor on @p stream drains, which only a kernel waiting on that
 *  predecessor at entry may ask for.
 *
 *  @par Statuses:
 *  - @c device_k The @p function is null, or the launch refuses a bad configuration or too
 *    much shared memory.
 */
template <typename... argument_types_>
status_t cuda_launch(cuda_api_t const& api, cuda_function_handle_t function, u32_t blocks, u32_t threads,
                     u32_t shared_bytes, cuda_stream_handle_t stream, cuda_overlap_t overlapping,
                     argument_types_... arguments) noexcept {
    static_assert((std::is_trivially_copyable_v<argument_types_> && ...), "Kernels take their arguments by bytes");
    if (!function) return status_code_t::device_k;
    int granted_bytes = 0;
    if (shared_bytes &&
        api.function_get_attribute(&granted_bytes, cuda_function_dynamic_shared_bytes_k, function) != cuda_success_k)
        return status_code_t::device_k;
    if (shared_bytes > static_cast<u32_t>(granted_bytes) &&
        api.function_set_attribute(function, cuda_function_dynamic_shared_bytes_k, static_cast<int>(shared_bytes)) !=
            cuda_success_k)
        return status_code_t::device_k;
    void* addresses[] = {static_cast<void*>(&arguments)...};
    cuda_launch_attribute_t overlap {cuda_launch_programmatic_serialization_k, {1}};
    cuda_launch_config_t config;
    config.grid_x = blocks, config.block_x = threads, config.shared_bytes = shared_bytes, config.stream = stream;
    config.attributes = &overlap, config.attributes_count = overlapping == cuda_overlap_t::overlapping_k ? 1u : 0u;
    return api.launch_kernel(&config, function, addresses, nullptr) == cuda_success_k ? status_code_t::success_k
                                                                                      : status_code_t::device_k;
}

static_assert(a_cuda_reservable_allocator<cuda_virtual_memory_allocator<byte_t>>,
              "Flat matrices reserve their VRAM through this allocator");

/** Claim counters a traversal context keeps: three for each of the insert waves one fill zeroes
 *  ahead, so overlapping launches chain wave after wave with no fill between them. Waves double
 *  from 32 rows, so no 32-bit ID range spans more than 28. */
inline constexpr u32_t cuda_claim_counters_k = 3 * (std::numeric_limits<u32_t>::digits -
                                                    std::countr_zero(vram_admission_ramp_floor_k) + 1);

/** One stream's device-side scratch for driving a CUDA index: the traversal arena, the batch
 *  staging, the output staging and the telemetry counters, riding the stream its allocator names
 *  and never opening one. Those buffers come from that stream's pool and only grow, so a context
 *  kept across calls allocates nothing once warm; the allocator carves only a call's own scratch,
 *  from a run its owner rewinds. Two contexts on one index share only the storage and the published
 *  counter, never scratch. Callers observe it through @c results, @ref spent and @ref matched, its
 *  scratch being the indexes' verbs' alone. */
template <a_cuda_allocator allocator_type_ = cuda_device_allocator_t>
struct cuda_traversal_context {
    using allocator_t = allocator_type_;
    using kernel_table_t = cuda_kernel_table_t;

    /** The single-query verb's staging, grown to the walk's breadth in pinned pages: the ascending
     *  matches, then, past them, the IDs and distances the device copies back. */
    struct results_t {
        growing_buffer<scored_node_t, cuda_pinned_allocator_t> entries_;
        std::size_t count_ = 0;

        scored_node_t* data() noexcept { return entries_.data(); }
        scored_node_t const* data() const noexcept { return entries_.data(); }
        scored_node_t& operator[](std::size_t rank) noexcept { return entries_[rank]; }
        scored_node_t const& operator[](std::size_t rank) const noexcept { return entries_[rank]; }
        std::size_t size() const noexcept { return count_; }
    };

    results_t results;

    /** Binds this context to @p allocator's stream and device, selecting that device first, since
     *  the event is born in the current context, allocates only the fixed-size counters from the
     *  stream's pool, and takes their host twins from the stream's pinned slots; sized buffers
     *  wait for the first verb. */
    cuda_traversal_context(allocator_t allocator) noexcept
        : results {growing_buffer<scored_node_t, cuda_pinned_allocator_t> {
              cuda_pinned_allocator_t {allocator.api(), allocator.device()}}},
          allocator_ {(cuda_set_device(allocator.api(), allocator.device()), allocator)}, //
          telemetry_ {cuda_make_unique(telemetry_allocator_t {device_allocator_t {allocator_}}, 1)},
          assigned_nodes_ {
              cuda_make_unique(counter_allocator_t {device_allocator_t {allocator_}}, cuda_claim_counters_k)},
          host_counters_ {take_counters_(allocator_.pinned_slots())},
          arena_ {nullptr, cuda_deleter<device_allocator_t> {device_allocator_t {allocator_}, 0}},
          staging_ {nullptr, cuda_deleter<device_allocator_t> {device_allocator_t {allocator_}, 0}},
          event_ {allocator_.api()} {}

    cuda_traversal_context(cuda_traversal_context const&) = delete;
    cuda_traversal_context& operator=(cuda_traversal_context const&) = delete;

    /** Every device buffer frees in stream order on the context's device, so a move is a
     *  member-wise steal. The pinned results and a plan's own run free at once, so they wait for
     *  the stream, and stay allocated where it failed. */
    cuda_traversal_context(cuda_traversal_context&&) noexcept = default;
    ~cuda_traversal_context() noexcept {
        bool const bound = cuda_set_device(api(), device()) == cuda_success_k;
        if (results.entries_.capacity() && (!bound || api().stream_synchronize(stream()) != cuda_success_k)) {
            results.entries_.abandon();
            if constexpr (!std::is_same_v<allocator_t, device_allocator_t>) allocator_.arena().abandon();
        }
    }

    cuda_stream_handle_t stream() const noexcept { return allocator_.stream(); }
    int device() const noexcept { return allocator_.device(); }
    cuda_api_t const& api() const noexcept { return allocator_.api(); }

    /** The allocator this context carves its scratch from, for a caller's own launches beside
     *  it. */
    allocator_t allocator() const noexcept { return allocator_; }

    /**
     *  @brief The table of @p fatbin on this context's stream, loaded through @p speller at the
     *      first ask there and kept until the stream dies.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The context rides no executor stream.
     *  - @c out_of_memory_k The table could not be allocated.
     *  - @c device_k The fatbin would not load, or lacks a required kernel.
     */
    template <typename speller_type_>
    expected<kernel_table_t const*> table_of(bytes_view_t fatbin, speller_type_ const& speller) const noexcept {
        kernel_tables<cuda_module_t>* const tables = allocator_.kernels();
        if (!tables) return {nullptr, status_code_t::uninitialized_k};
        return tables->table_of(api(), device(), fatbin, speller);
    }

    /** Whether this context can walk at all: every device-side word and its host twin claimed, and
     *  its event born. */
    explicit operator bool() const noexcept { return telemetry_ && assigned_nodes_ && host_counters_ && event_; }

    /** Waits for every transfer and launch queued on this context's stream - one stream's
     *  completion, the executor's @c drain being the fleet's - sleeping on the context's event
     *  instead of spinning a core. Selects the context's device first, since an event records only
     *  in its own device's context. */
    status_t wait() noexcept {
        if (cuda_set_device(api(), device()) != cuda_success_k) return status_code_t::device_k;
        if (status_t const recorded = record(); failed(recorded)) return recorded;
        return event_.wait();
    }

    /**
     *  @brief Marks everything queued on this context's stream so far as the submission
     *      @ref finished polls, behind the copy of the telemetry @ref spent reads; the context's
     *      device must be current.
     *
     *  @par Statuses:
     *  - @c device_k The context has no counters.
     */
    status_t record() noexcept {
        if (!host_counters_ || cuda_copy_async(api(), &host_counters_->telemetry, telemetry_.get(),
                                               sizeof(vram_telemetry_block_t), stream()) != cuda_success_k)
            return status_code_t::device_k;
        return event_.record(stream());
    }

    /**
     *  @brief Polls whether the submission @ref record captured finished without blocking, so one
     *      host thread awaits whichever of several streams finishes first.
     *
     *  @par Statuses:
     *  - @c device_k The event was never created.
     */
    status_t finished() const noexcept { return event_.finished(); }

    /** The telemetry of the last submission, zeroed when it was queued; read once it finished. */
    vram_telemetry_block_t spent() const noexcept {
        return host_counters_ ? host_counters_->telemetry : vram_telemetry_block_t {};
    }

    /**
     *  @brief Queues on this context's stream the copy of the device word @p total into the host
     *      twin @ref matched reads, behind everything queued here so far.
     *
     *  @par Statuses:
     *  - @c device_k The context has no counters, or the copy refused.
     */
    status_t copy_matched(std::size_t const* total) noexcept {
        return host_counters_ && cuda_copy_async(api(), &host_counters_->matched, total, sizeof(std::size_t),
                                                 stream()) == cuda_success_k
                   ? status_code_t::success_k
                   : status_code_t::device_k;
    }

    /** The word @ref copy_matched last copied, such as the matches a batch found; read once it
     *  finished. */
    std::size_t matched() const noexcept { return host_counters_ ? host_counters_->matched : 0; }

    /** The stream-ordered pool behind the allocator's stream, where the context's own buffers live,
     *  so they outlive every rewind of a run the allocator carves from. */
    using device_allocator_t = cuda_device_allocator_t;
    using telemetry_allocator_t = cuda_device_allocator<vram_telemetry_block_t>;
    using counter_allocator_t = cuda_device_allocator<u32_t>;
    using bytes_ptr_t = cuda_unique_ptr<byte_t, allocator_t>;
    using device_bytes_ptr_t = cuda_unique_ptr<byte_t, device_allocator_t>;

    /** The host's twins of the device counters, copied behind each @ref record, and the word
     *  @ref copy_matched copies. */
    struct host_counters_t {
        vram_telemetry_block_t telemetry;
        std::size_t matched;
    };
    static_assert(sizeof(host_counters_t) <= cuda_pinned_slots_t::slot_bytes_k &&
                      alignof(host_counters_t) <= cuda_pinned_slots_t::slot_bytes_k,
                  "A context's counters fit one pinned slot");

    /** Gives a context's counters back to the pinned slots of the stream they came from. */
    struct counters_return_t {
        cuda_pinned_slots_t* pinned_slots = nullptr;
        void operator()(host_counters_t* counters) const noexcept { pinned_slots->give_back(counters); }
    };
    using host_counters_ptr_t = std::unique_ptr<host_counters_t, counters_return_t>;

    /** Zeroed counters in a slot of @p pinned_slots, or null when none is free or it cannot pin. */
    static host_counters_ptr_t take_counters_(cuda_pinned_slots_t* pinned_slots) noexcept {
        void* const slot = pinned_slots ? pinned_slots->take() : nullptr;
        return {slot ? new (slot) host_counters_t {} : nullptr, counters_return_t {pinned_slots}};
    }

    allocator_t allocator_;

    /** Monotone epoch floor over the arena's visited slots, so the arena is zeroed only when
     *  freshly allocated, laid out anew or when the 32-bit epoch space wraps, never per launch. */
    u64_t epoch_floor_ = 0;

    /** The slice and visited-set widths the arena was last zeroed for, see @ref take_epochs. */
    u32_t slice_bytes_ = 0;
    u32_t visited_bytes_ = 0;

    /** The device-side counters of the last submission, zeroed when it was queued. */
    cuda_unique_ptr<vram_telemetry_block_t, telemetry_allocator_t> telemetry_;

    /** Entries the current launch's batch warps have assigned themselves so far: a builder's nodes,
     *  or a walk's queries; @ref cuda_claim_counters_k words, the first serving one launch. */
    cuda_unique_ptr<u32_t, counter_allocator_t> assigned_nodes_;

    /** Taken from the stream's page-locked slots, so the copies @ref record queues into it
     *  never wait on the device, and no context pins memory of its own. */
    host_counters_ptr_t host_counters_;
    device_bytes_ptr_t arena_;
    std::size_t arena_bytes_ = 0;
    device_bytes_ptr_t staging_;
    std::size_t staging_bytes_ = 0;

    /** The point on the stream @ref wait and @ref finished await. */
    cuda_event_t event_;

    /** Grows the traversal arena to @p bytes where it holds less: the exact visited sets and spill
     *  tails of every resident warp, and a builder's scratch when shared memory cannot fit it,
     *  kept across calls; @c out_of_memory_k on exhaustion. */
    status_t reserve_arena(std::size_t bytes) noexcept {
        // Recycled bytes may still hold another context's visited stamps.
        if (bytes > arena_bytes_) slice_bytes_ = 0;
        return reserve_(arena_, arena_bytes_, bytes);
    }

    /** Reserves @p bytes of the arena as @ref reserve_arena does, for a launch laying its scratch
     *  over the visited sets, so the next walks' epochs zero them. */
    status_t reserve_arena_scratch(std::size_t bytes) noexcept {
        if (bytes) slice_bytes_ = 0;
        return reserve_(arena_, arena_bytes_, bytes);
    }

    /**
     *  @brief Takes @p count epochs off the floor for one launch's walks, answering the first.
     *
     *  Zeroes the arena first when it grew or held a launch's scratch since the last zeroing, when
     *  its slices of @p slice_bytes lead with a visited set of @p visited_bytes laid out unlike the
     *  last zeroed ones, whose old tails could read as visited, or when the 32-bit epoch space
     *  would wrap, never per launch; a refused zeroing spends the arena, so a retry zeroes it.
     */
    expected<u32_t> take_epochs(std::size_t count, u32_t slice_bytes, u32_t visited_bytes) noexcept {
        if (slice_bytes != slice_bytes_ || visited_bytes != visited_bytes_ || epoch_floor_ + count > 0xFFFFFFFEull) {
            if (cuda_fill_async(api(), arena_.get(), 0, arena_bytes_, stream()) != cuda_success_k) {
                arena_bytes_ = 0;
                return {0, status_code_t::device_k};
            }
            epoch_floor_ = 0;
            slice_bytes_ = slice_bytes, visited_bytes_ = visited_bytes;
        }
        u32_t const first = static_cast<u32_t>(epoch_floor_);
        epoch_floor_ += count;
        return {first, status_code_t::success_k};
    }

    /** Grows the staging for one batch's device transport to @p bytes where it holds less, an
     *  insert's padded vectors or a search's queries and result IDs; @c out_of_memory_k when the
     *  pool has no room. */
    status_t reserve_staging(std::size_t bytes) noexcept { return reserve_(staging_, staging_bytes_, bytes); }

    /** Grows @p buffer to @p bytes when @p capacity falls short. */
    status_t reserve_(device_bytes_ptr_t& buffer, std::size_t& capacity, std::size_t bytes) noexcept {
        if (bytes <= capacity) return status_code_t::success_k;
        // The deleter already holds the stream's pool, so only the allocation and its count
        // change; the old one frees behind the work queued on it.
        buffer.reset(buffer.get_deleter().allocator.allocate(bytes));
        buffer.get_deleter().count = bytes;
        capacity = buffer ? bytes : 0;
        return buffer ? status_code_t::success_k : status_code_t::out_of_memory_k;
    }
};

static_assert(a_cuda_reservable_allocator<cuda_unified_allocator<byte_t>>,
              "Unified memory backs flat matrices where VRAM cannot be reserved");
static_assert(a_cuda_allocator<cuda_device_allocator_t>, "Device buffers place their bytes through this allocator");
static_assert(a_cuda_allocator<cuda_arena_allocator_t>, "Stream scratch carves its bytes through this allocator");
static_assert(a_cuda_allocator<cuda_pinned_allocator_t>,
              "Pinned host mirrors place their bytes through this allocator");
static_assert(std::allocator_traits<cuda_device_allocator_t>::propagate_on_container_move_assignment::value &&
                  std::allocator_traits<cuda_device_allocator_t>::propagate_on_container_swap::value &&
                  !std::allocator_traits<cuda_device_allocator_t>::is_always_equal::value,
              "A device placement moves with its storage, and two devices never free each other's bytes");
static_assert(std::allocator_traits<cuda_pinned_allocator_t>::propagate_on_container_move_assignment::value &&
                  std::allocator_traits<cuda_pinned_allocator_t>::propagate_on_container_swap::value &&
                  !std::allocator_traits<cuda_pinned_allocator_t>::is_always_equal::value,
              "A pinned placement moves with its storage, and two placements never free each other's bytes");
static_assert(!std::allocator_traits<cuda_arena_allocator_t>::propagate_on_container_move_assignment::value &&
                  !std::allocator_traits<cuda_arena_allocator_t>::propagate_on_container_swap::value &&
                  !std::is_move_assignable_v<cuda_arena_allocator_t>,
              "An arena stays with the stream that owns it, so containers never move or swap it");

/** The kernels a stream launches: the process's tables, which the GPU runtime owns. */
using cuda_kernels_t = kernel_tables<cuda_module_t>*;

/**
 *  @brief USearch's memory on one NVIDIA stream: the pinned slots its contexts copy counters into,
 *      the run every call's scratch carves from, the contexts kept over that run, and the process's
 *      kernel tables they launch through.
 *
 *  Opened in place once its stream record sits in the executor, as its allocators point at that
 *  record's stream owner, which never moves; released with the device bound after the stream
 *  drained, the contexts first, then the run, then the pinned slots.
 */
struct cuda_scratch_t {

    /** One device's run of scratch, carved and rewound between calls; it only grows, by
     *  @ref reserve, since relocation would be a host loop over device bytes. Plain driver memory,
     *  as shards on other devices copy their outputs into the first one's, and a stream-ordered
     *  pool admits its own device alone. */
    using arena_t = growing_arena<cuda_driver_allocator<>>;

    /** A walk's context on one stream, carving a call's scratch from that stream's run. */
    using traversal_context_t = cuda_traversal_context<cuda_arena_allocator_t>;

    /** The pinned slots every traversal context on this stream copies its counters into, held
     *  apart so its allocators keep their address. */
    allocated_pointer<cuda_pinned_slots_t, forkunion_allocator_t> pinned_slots;

    /** The ceiling on the run's bytes, zero for none. */
    std::size_t limit = 0;

    /** The scratch a call carves from, rewound and only grown by @ref reserve. */
    arena_t arena {cuda_driver_allocator<> {}};

    /** Bytes of the one chunk @ref reserve left the run with, fewer than it holds once a carve
     *  outgrew it. */
    std::size_t run_bytes = 0;

    /** The contexts @ref reserve keeps over @c arena, one per shard this stream serves, alive
     *  across calls with their buffers, events and pinned slots. */
    growing_buffer<traversal_context_t, forkunion_allocator_t> contexts {forkunion_allocator_t {no_memory_domain_k}};

    /** The host bytes a call's fan-out carves its per-shard lists from, on the executor's first
     *  stream alone; rewound by each call under the claim and only grown, so a warm call allocates
     *  nothing, and placed by first touch, as only the calling thread reads them. */
    growing_arena<forkunion_allocator_t> host_arena {forkunion_allocator_t {no_memory_domain_k}};

    /**
     *  @brief Binds the scratch to @p stream, whose device is current, pointing its kernels
     *      at the @c cuda_kernels of @p runtime.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k The pinned slots could not be allocated.
     */
    template <typename stream_type_, typename runtime_type_>
    status_t open(stream_type_& stream, runtime_type_& runtime, std::size_t& scratch_limit) noexcept {
        limit = scratch_limit;
        stream.kernels = &runtime.cuda_kernels;
        pinned_slots = allocate_unique<cuda_pinned_slots_t>(forkunion_allocator_t {}, stream.handle.api(),
                                                            static_cast<int>(stream.ordinal));
        if (!pinned_slots) return status_code_t::out_of_memory_k;
        arena = arena_t {cuda_driver_allocator<> {&stream.handle.api(), static_cast<int>(stream.ordinal)}};
        return status_code_t::success_k;
    }

    /**
     *  @brief Rewinds the run for the carves to come, growing it to @p bytes where it holds less,
     *      and keeps @p contexts_count contexts over it, opening only the missing ones.
     *
     *  The device of @p stream is current. A warm call asks no more and allocates nothing. A run
     *  too narrow, or one a carve outgrew, waits for @p stream first, as the driver frees its
     *  chunks at once.
     *
     *  @par Statuses:
     *  - @c out_of_memory_k The run or a context could not grow.
     *  - @c device_k The device failed what still rode the old run, which stays allocated.
     */
    template <typename stream_type_>
    status_t reserve(stream_type_ const& stream, std::size_t bytes, std::size_t contexts_count = 0) noexcept {
        if (arena.capacity() == run_bytes && run_bytes >= bytes) arena.clear();
        else {
            if (arena.capacity() && stream.handle.api().stream_synchronize(stream.handle) != cuda_success_k)
                return abandon(), status_code_t::device_k;
            arena.clear();
            if (arena.capacity() < bytes) {
                arena.reset();
                if (failed(arena.reserve_exactly(bytes))) return status_code_t::out_of_memory_k;
            }
            run_bytes = arena.capacity();
        }
        if (contexts.size() >= contexts_count) return status_code_t::success_k;
        if (failed(contexts.reserve_exactly(contexts_count))) return status_code_t::out_of_memory_k;
        while (contexts.size() != contexts_count) {
            traversal_context_t context {cuda_arena_allocator_t {arena, stream}};
            if (!context) return status_code_t::out_of_memory_k;
            contexts.push_back_reserved(std::move(context));
        }
        return status_code_t::success_k;
    }

    /** Frees the contexts and the run in the order of the drained @p stream, whose device is
     *  current. The null legacy stream, whose record dies undrained, drains here first when it
     *  holds contexts or a run, so no copy still reads them once its call's executor dies; an empty
     *  scratch queued nothing and skips the wait, which would stall every blocking stream. */
    template <typename stream_type_>
    void release(stream_type_& stream) noexcept {
        if (!stream.handle && (contexts.size() || arena.capacity()))
            if (status_t const drained = stream.wait(); drained.failed()) return abandon();
        contexts.reset();
        arena.reset();
    }

    /** Forgets all the scratch, as a failed device may still write it, so the next @ref reserve
     *  opens it anew; the contexts stay readable, as nothing frees them. */
    void abandon() noexcept {
        contexts.abandon(), arena.abandon();
        if (pinned_slots) pinned_slots->abandon();
    }
};

#pragma region Shared VRAM Executor

/**
 *  @brief The streams a call queues on, one per entry of the devices it was spawned over, in the
 *      caller's order, each with the event its waits sleep on, its kernels and the engine's memory.
 *
 *  Work is queued, never waited on, so one host thread drives every device. Each stream record is
 *  built in place on the heap and never moves, so the memory may point at its stream owner; it
 *  dies draining its stream, then releasing its memory with its device bound, then closing its
 *  event and its stream.
 */
struct cuda_executor_t {

    /** The engine's memory on one stream. */
    using scratch_t = cuda_scratch_t;

    /** One call's hold on the executor: the word it set, which it clears when it dies. Move-only,
     *  so exactly one owner releases the hold. */
    class claim_t {
      public:
        claim_t() noexcept = default;
        explicit claim_t(u32_t& held_word) noexcept : held_word_(&held_word) {}
        claim_t(claim_t&& other) noexcept : held_word_(std::exchange(other.held_word_, nullptr)) {}
        claim_t& operator=(claim_t&& other) noexcept {
            std::swap(held_word_, other.held_word_);
            return *this;
        }
        claim_t(claim_t const&) = delete;
        claim_t& operator=(claim_t const&) = delete;
        ~claim_t() noexcept {
            if (held_word_) fu::standard_atomic_ref<u32_t>(*held_word_).store(0, std::memory_order_release);
        }

      private:
        u32_t* held_word_ = nullptr;
    };

    inline static constexpr gpu_vendor_t vendor_k = gpu_vendor_t::nvidia_k;

    /** One device's stream: what it queues on, the event its waits sleep on, the kernels it
     *  launches, and the engine's memory, declared last so it dies first. */
    struct stream_t {

        /** The CUDA ordinal of the device this stream queues on, as the GPU runtime lists it. */
        std::size_t ordinal = 0;

        /** The stream this executor opened, destroyed after everything queued on it; empty for a
         *  caller's. */
        cuda_opened_stream_t opened;

        /** What it queues on: the stream above, the caller's, or the device's null legacy
         *  stream. */
        cuda_stream_t handle;

        /** What @ref wait records and sleeps on, so a wait frees its core. */
        cuda_event_t event;

        /** The kernels this stream launches, as the engine resolves them when the record opens. */
        cuda_kernels_t kernels = {};

        /** The engine's memory, safe to reuse only in this stream's queue order, opened once this
         *  record sits in the executor. */
        scratch_t memory;

        /** Queues on @p owned of device @p device, which is current, as the event is born there. */
        stream_t(std::size_t device, cuda_opened_stream_t&& owned) noexcept
            : ordinal(device), opened(std::move(owned)), handle(opened), event(handle.api()) {}

        /** Queues on the caller's @p named or the device's legacy stream, neither of them owned. */
        stream_t(std::size_t device, cuda_stream_t named) noexcept
            : ordinal(device), handle(named), event(handle.api()) {}
        stream_t(stream_t const&) = delete;
        stream_t& operator=(stream_t const&) = delete;

        /** Drains the stream, the caller's included, then releases the memory in its order with the
         *  device bound, or gives it up when the drain fails, and drains those frees too, so a
         *  caller may destroy theirs; the event and an opened stream close after. The device's
         *  legacy stream has nothing of this record's own to drain. */
        ~stream_t() noexcept {
            if (status_t const ready = handle ? wait() : bind(); ready.failed()) memory.abandon();
            else {
                memory.release(*this);
                if (handle) handle.api().stream_synchronize(handle);
            }
        }

        /**
         *  @brief Makes this stream's device current on the calling thread.
         *
         *  @par Statuses:
         *  - @c device_k The device could not be made current.
         */
        status_t bind() const noexcept {
            if (cuda_set_device(handle.api(), static_cast<int>(ordinal)) != cuda_success_k)
                return {status_code_t::device_k, "Device selection failed"};
            return {};
        }

        /**
         *  @brief Waits for everything queued on this stream so far, recording the event with the
         *      device bound and sleeping on it.
         *
         *  @par Statuses:
         *  - @c device_k The device could not be bound, or it failed the work.
         */
        status_t wait() noexcept {
            if (status_t const bound = bind(); bound.failed()) return bound;
            if (status_t const recorded = event.record(handle); recorded.failed()) return recorded;
            return event.wait();
        }

        /**
         *  @brief Queues on this stream a wait for everything @p other queued so far, marking it
         *      with its device bound, so work here follows work there without the host waiting;
         *      the two may sit on different devices.
         *
         *  @par Statuses:
         *  - @c device_k A device could not be bound, or the driver refused the mark or the wait.
         */
        status_t follow(stream_t& other) noexcept {
            if (status_t const bound = other.bind(); bound.failed()) return bound;
            if (status_t const recorded = other.event.record(other.handle); recorded.failed()) return recorded;
            if (status_t const bound = bind(); bound.failed()) return bound;
            if (handle.api().stream_wait_event(handle, other.event, 0) != cuda_success_k)
                return {status_code_t::device_k, "The stream refused to wait on the mark"};
            return {};
        }

        /**
         *  @brief Queues an allocation of @p bytes in this stream's order, its device current,
         *      answering its address.
         *
         *  @par Statuses:
         *  - @c out_of_memory_k The device refused the allocation.
         */
        expected<std::uintptr_t> allocate_async(std::size_t bytes) noexcept {
            cuda_device_address_t address = 0;
            if (handle.api().allocate_async(&address, bytes, handle) != cuda_success_k)
                return {0, {status_code_t::out_of_memory_k, "The device refused an allocation"}};
            return {static_cast<std::uintptr_t>(address), status_code_t::success_k};
        }

        /** Queues freeing @p address, which @ref allocate_async answered, in this stream's
         *  order. */
        void free_async(std::uintptr_t address) noexcept { handle.api().free_async(address, handle); }

        /**
         *  @brief Queues a copy of @p bytes from @p source to @p target, either side the host's
         *      or a device's, as unified addressing tells apart; the device is current.
         *
         *  @par Statuses:
         *  - @c device_k The driver refused the copy.
         */
        status_t copy_async(std::uintptr_t target, std::uintptr_t source, std::size_t bytes) noexcept {
            if (handle.api().copy_async(target, source, bytes, handle) != cuda_success_k)
                return {status_code_t::device_k, "The driver refused a copy"};
            return {};
        }

        /** Queues a copy of @p source into device memory at @p target, as @ref copy_async does. */
        status_t upload_async(std::uintptr_t target, bytes_view_t source) noexcept {
            return copy_async(target, reinterpret_cast<std::uintptr_t>(source.data()), source.size());
        }

        /** Queues a copy of device memory at @p source into @p target, as @ref copy_async does. */
        status_t download_async(bytes_span_t target, std::uintptr_t source) noexcept {
            return copy_async(reinterpret_cast<std::uintptr_t>(target.data()), source, target.size());
        }

        /**
         *  @brief Queues setting @p bytes at @p target to @p value; the device is current.
         *
         *  @par Statuses:
         *  - @c device_k The driver refused the fill.
         */
        status_t fill_async(std::uintptr_t target, byte_t value, std::size_t bytes) noexcept {
            if (handle.api().fill_async(target, static_cast<unsigned char>(value), bytes, handle) != cuda_success_k)
                return {status_code_t::device_k, "The driver refused a fill"};
            return {};
        }
    };

    cuda_executor_t() noexcept = default;
    cuda_executor_t(cuda_executor_t&& other) noexcept { swap(other); }
    cuda_executor_t& operator=(cuda_executor_t&& other) noexcept { return swap(other), *this; }
    cuda_executor_t(cuda_executor_t const&) = delete;
    cuda_executor_t& operator=(cuda_executor_t const&) = delete;
    ~cuda_executor_t() noexcept {
        if (!streams_count_) return;
        cuda_caller_context_t const caller {streams_[0]->handle.api()};
        for (auto& opened : streams_) opened.reset();
    }

    /** Exchanges the stream records, none of which moves in memory; the hold stays, since a move
     *  with a call in flight is misuse. */
    void swap(cuda_executor_t& other) noexcept {
        std::swap(streams_, other.streams_);
        std::swap(streams_count_, other.streams_count_);
    }

    /**
     *  @brief Claims the executor for one call, answering the hold, which releases it when it dies.
     *
     *  @par Statuses:
     *  - @c contended_k Another call holds the executor.
     */
    expected<claim_t> claim() noexcept {
        if (fu::standard_atomic_ref<u32_t>(held_).exchange(1, std::memory_order_acquire))
            return {{}, {status_code_t::contended_k, "Another call holds the executor"}};
        return {claim_t {held_}, status_code_t::success_k};
    }

    /**
     *  @brief Spawns one non-blocking stream per entry of @p devices through @p api, or adopts
     *      @p streams, one per entry and on it.
     *
     *  Each stream's memory and kernels open with @p memory_arguments. An adopted stream stays the
     *  caller's: the executor waits for it when it dies, and the caller destroys it after.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k No device is named, more than a listing holds, the @p streams count
     *    differs from theirs, or a stream is null or a default one.
     *  - @c config_mismatch_k A stream sits off its device's primary context.
     *  - @c device_k There is no driver, or a device refused its stream or its event.
     *  - @c out_of_memory_k A stream record or its memory could not be allocated.
     */
    template <typename... memory_arguments_>
    static expected<cuda_executor_t> spawn(cuda_api_t& api, std::span<int const> devices,
                                           std::span<void* const> streams,
                                           memory_arguments_&... memory_arguments) noexcept {
        if (!streams.empty() && streams.size() != devices.size())
            return {{}, {status_code_t::invalid_argument_k, "One stream per device"}};
        for (std::size_t index = 0; index != streams.size(); ++index)
            if (status_t const checked = cuda_stream_t::adoptable(api, static_cast<std::size_t>(devices[index]),
                                                                  streams[index]);
                checked.failed())
                return {{}, checked};
        return build(api, devices, streams, memory_arguments...);
    }

    /** Waits for everything queued on every stream - the fleet's completion - keeping the first
     *  failure while every stream drains. */
    status_t wait() noexcept {
        if (!streams_count_) return {};
        cuda_caller_context_t const caller {streams_[0]->handle.api()};
        status_t first;
        for (std::size_t index = 0; index != streams_count_; ++index)
            if (status_t const drained = streams_[index]->wait(); drained.failed() && first.succeeded())
                first = drained;
        return first;
    }

    /** The stream at @p index, in the order the devices were named. */
    stream_t& stream(std::size_t index) noexcept { return *streams_[index]; }
    stream_t const& stream(std::size_t index) const noexcept { return *streams_[index]; }

    /** Streams this executor drives, one per device. */
    std::size_t size() const noexcept { return streams_count_; }

    /** Builds one stream record per entry of @p devices, with that device current, over its entry
     *  of @p streams, null for the legacy one, or over a stream it opens when they are empty, and
     *  opens the record's memory and kernels in place. */
    template <typename... memory_arguments_>
    static expected<cuda_executor_t> build(cuda_api_t& api, std::span<int const> devices,
                                           std::span<void* const> streams,
                                           memory_arguments_&... memory_arguments) noexcept {
        if (devices.empty() || devices.size() > gpu_devices_capacity_k)
            return {{}, {status_code_t::invalid_argument_k, "An executor names one to a listing's devices"}};
        cuda_caller_context_t const caller {api};
        cuda_executor_t executor;
        for (std::size_t index = 0; index != devices.size(); ++index) {
            int const device = devices[index];
            if (api.retain_device(device) != cuda_success_k || cuda_set_device(api, device) != cuda_success_k)
                return {{}, {status_code_t::device_k, "Device selection failed"}};
            allocated_pointer<stream_t, st::default_allocator_t>& record = executor.streams_[executor.streams_count_];
            std::size_t const ordinal = static_cast<std::size_t>(device);
            if (streams.empty()) {
                auto [opened, open_status] = cuda_opened_stream_t::open(api);
                if (open_status.failed()) return {{}, open_status};
                record = allocate_unique<stream_t>(st::default_allocator_t {}, ordinal, std::move(opened));
            }
            else {
                cuda_stream_t const named {api, static_cast<cuda_stream_handle_t>(streams[index])};
                record = allocate_unique<stream_t>(st::default_allocator_t {}, ordinal, named);
            }
            if (!record) return {{}, {status_code_t::out_of_memory_k, "No room for a stream record"}};
            ++executor.streams_count_;
            if (!record->event) return {{}, {status_code_t::device_k, "Driver refused a stream event"}};
            if (status_t const opened_memory = record->memory.open(*record, memory_arguments...);
                opened_memory.failed())
                return {{}, opened_memory};
        }
        return {std::move(executor), status_code_t::success_k};
    }

  private:
    /** One record per named entry, in the caller's order, each on the heap so it never moves. */
    allocated_pointer<stream_t, st::default_allocator_t> streams_[gpu_devices_capacity_k];
    std::size_t streams_count_ = 0;

    /** One while a caller drives the streams, set and cleared through the class's atomic
     *  reference; never swapped. */
    u32_t held_ = 0;
};

#pragma endregion Shared VRAM Executor

/**
 *  @brief Spawns an executor ordering a call without one on the null legacy stream of every
 *      entry of @p devices, opening no stream, so the call is final once its work drains.
 *
 *  Each stream's memory opens with @p memory_arguments.
 *
 *  @par Statuses:
 *  - @c invalid_argument_k No device is named, or more than a listing holds.
 *  - @c device_k A device could not be bound.
 *  - @c out_of_memory_k A stream record or its memory could not be allocated.
 */
template <typename... memory_arguments_>
expected<cuda_executor_t> on_default_streams(cuda_api_t& api, std::span<int const> devices,
                                             memory_arguments_&... memory_arguments) noexcept {
    std::array<void*, gpu_devices_capacity_k> const legacy {};
    return cuda_executor_t::build(api, devices, legacy, memory_arguments...);
}

/**
 *  @brief Rewinds the memory of @p stream for the carves to come, growing its run to @p bytes,
 *      with its device bound, and keeps @p contexts_count contexts over it.
 *
 *  Only missing contexts open, so a warm call asks no more and allocates nothing.
 *
 *  @par Statuses:
 *  - @c out_of_memory_k The @p bytes pass the stream's ceiling, or a run or a context could not
 *    grow.
 *  - @c device_k The device could not be bound.
 */
inline status_t reserve_scratch(cuda_executor_t::stream_t& stream, std::size_t bytes,
                                std::size_t contexts_count = 0) noexcept {
    if (stream.memory.limit && bytes > stream.memory.limit) return status_code_t::out_of_memory_k;
    if (status_t const bound = stream.bind(); failed(bound)) return bound;
    return stream.memory.reserve(stream, bytes, contexts_count);
}

/** Bytes of shared memory a block keeps to itself on the smallest of @p executor 's devices, the
 *  twin of @c ram_executor_t::cache_bytes_per_core, asked of the driver at each call; zero where a
 *  device refuses the query. */
inline std::size_t cache_bytes_per_core(cuda_executor_t const& executor) noexcept {
    std::size_t smallest = 0;
    for (std::size_t index = 0; index != executor.size(); ++index) {
        cuda_executor_t::stream_t const& stream = executor.stream(index);
        auto const [specs, status] = cuda_device_specs_t::query(stream.handle.api(), static_cast<int>(stream.ordinal));
        if (failed(status)) return 0;
        std::size_t const bytes = specs.cache_bytes_per_core();
        smallest = smallest ? min_of(smallest, bytes) : bytes;
    }
    return smallest;
}

/** The NVIDIA types and driver calls a vendor-neutral VRAM index declares itself with and queues
 *  through; every copy tells its direction apart by unified addressing. */
struct cuda_vendor_t {
    using api_t = cuda_api_t;
    using stream_handle_t = cuda_stream_handle_t;
    using event_t = cuda_event_t;
    using pinned_slots_t = cuda_pinned_slots_t;
    using pinned_allocator_t = cuda_pinned_allocator_t;
    using device_specs_t = cuda_device_specs_t;
    using address_space_t = cuda_address_space_t;
    using executor_t = cuda_executor_t;
    using kernel_table_t = cuda_kernel_table_t;

    template <typename allocator_type_>
    using traversal_context = cuda_traversal_context<allocator_type_>;

    /**
     *  @brief Makes the primary context of device @p ordinal current on the calling thread.
     *
     *  @par Statuses:
     *  - @c device_k The @p ordinal is past the device listing.
     */
    static status_t select(api_t const& api, int ordinal) noexcept { return verdict_(cuda_set_device(api, ordinal)); }

    /** Queues a copy of @p bytes from @p from to @p to on @p stream, in either direction. */
    static status_t copy(api_t const& api, void* to, void const* from, std::size_t bytes,
                         stream_handle_t stream) noexcept {
        return verdict_(cuda_copy_async(api, to, from, bytes, stream));
    }

    /** Queues a copy of @p height rows of @p width bytes between pitched buffers on @p stream. */
    static status_t copy_2d(api_t const& api, void* to, std::size_t to_pitch, void const* from, std::size_t from_pitch,
                            std::size_t width, std::size_t height, stream_handle_t stream) noexcept {
        return verdict_(cuda_copy_2d_async(api, to, to_pitch, from, from_pitch, width, height, stream));
    }

    /** Queues setting @p bytes at @p to to @p value on @p stream. */
    static status_t fill(api_t const& api, void* to, u8_t value, std::size_t bytes, stream_handle_t stream) noexcept {
        return verdict_(cuda_fill_async(api, to, value, bytes, stream));
    }

    /** Queues setting @p count 32-bit words at @p to to @p value on @p stream. */
    static status_t fill_words(api_t const& api, void* to, u32_t value, std::size_t count,
                               stream_handle_t stream) noexcept {
        return verdict_(api.fill_words_async(cuda_address(to), value, count, stream));
    }

    /** Sleeps until everything queued on @p stream finished. */
    static status_t synchronize(api_t const& api, stream_handle_t stream) noexcept {
        return verdict_(api.stream_synchronize(stream));
    }

    /** Queues on @p stream a wait for everything @p event recorded last. */
    static status_t follow(api_t const& api, stream_handle_t stream, event_t const& event) noexcept {
        return verdict_(api.stream_wait_event(stream, event, 0));
    }

  private:
    static status_t verdict_(cuda_result_t result) noexcept {
        return result == cuda_success_k ? status_code_t::success_k : status_code_t::device_k;
    }
};

/** Writes every NVIDIA device @p api reaches into @p into, in CUDA ordinal order, as the driver
 *  reports it, and answers how many it wrote; none without a driver. */
inline std::size_t list_nvidia_gpu_devices(cuda_api_t const& api, std::span<gpu_device_t> into) noexcept {
    std::size_t count = 0;
    int devices_count = 0;
    if (!api || api.get_device_count(&devices_count) != cuda_success_k) return count;
    for (int ordinal = 0; ordinal != devices_count && count != into.size(); ++ordinal) {
        auto const [specs, status] = cuda_device_specs_t::query(api, ordinal);
        if (failed(status)) continue;
        gpu_device_t& device = into[count++];
        device = {gpu_vendor_t::nvidia_k,
                  static_cast<u32_t>(ordinal),
                  static_cast<u32_t>(specs.compute_major),
                  static_cast<u32_t>(specs.compute_minor),
                  specs.warp_lanes,
                  specs.multiprocessor_count,
                  specs.vram_bytes};
        int handle = 0;
        if (api.get_device(&handle, ordinal) == cuda_success_k)
            api.get_device_name(device.name, static_cast<int>(sizeof(device.name)), handle);
    }
    return count;
}

} // namespace unum::usearch::utilities
