/**
 *  @file src_stub/types.cpp
 *  @author Ash Vardanian
 *  @date September 5, 2026
 *  @brief The vocabulary verbs that belong to no modality - outcomes, arenas, executors, version,
 *      capabilities.
 *
 *  The engine renders the capability strings from NumKong's dispatch mask in @c src/types.cpp. A
 *  stand-in dispatches to nothing, so it reports @c serial and says so wherever a binding asks.
 *
 *  Its executors start no threads: every call runs on its caller at submission, whatever its
 *  completion, and one that meets a running call on its executor finishes contended. Only the RAM
 *  constructors succeed.
 */
#include <algorithm>   // `std::find`, `std::any_of` - searches & sorts of short lists
#include <mutex>       // `std::mutex`, `std::lock_guard`, `std::unique_lock` - one thread at a time
#include <string_view> // `std::string_view` - the one name a capability list holds
#include <variant>     // `std::visit` - one of several executors or kinds
#include <vector>      // `std::vector` - lists a case grows

#include <usearch_features.h> // `dense_dtypes_compiled_k` & kin - generated from `cmake/usearch_features.cmake`

#include "usearch/types.h"        // `usearch_status_name`, `usearch_arena_close` - the verbs defined here
#include "usearch/shapes_index.h" // `usearch_shapes_metric_chamfer_k` - the kinds the stand-in scores

#include "lib.hpp" // `propagate_error`, `serial_atomic_ref` - the stub's outcomes & words

/* CMake reads the name off VERSION, so a candidate's suffix reaches it; the macros keep numbers. */
#if !defined(USEARCH_VERSION_NAME)
#error "USEARCH_VERSION_NAME comes from VERSION through the build"
#endif

using namespace unum::usearch;
using namespace unum::usearch::stub;

namespace unum {
namespace usearch {
namespace stub {

#pragma region Calls

/** Every call running on some caller's thread, so a wait or a free finds the calls using its handle
 *  without asking each executor. */
struct calls_t {
    std::mutex guard;

    /** Counted up whenever a running call becomes final, under @c guard; waiters read it bare. */
    util::u32_t finished = 0;

    /** Calls running on some caller's thread right now, each owned by the frame that runs it. */
    std::vector<call_t const*> running;
};

static calls_t calls;

/** Runs @p call, already listed as running, then delists it and wakes every waiter. */
static void run_listed(call_t& call) {
    std::visit([&](auto& arguments) { call.verb(&arguments); }, call.arguments);
    std::lock_guard<std::mutex> lock(calls.guard);
    calls.running.erase(std::find(calls.running.begin(), calls.running.end(), &call));
    serial_atomic_ref<util::u32_t>(calls.finished).store_add(1, std::memory_order_release);
}

void run_holding(call_t call, usearch_outcome_t* outcome) {
    {
        std::lock_guard<std::mutex> lock(calls.guard);
        if (reject_closed(call.held_executor, outcome)) return;
        if (reject_if(std::any_of(calls.running.begin(), calls.running.end(),
                                  [&](call_t const* running) {
                                      return call.held_executor && running->held_executor == call.held_executor;
                                  }),
                      usearch_status_contended_k, "Another call holds the executor", outcome))
            return;
        calls.running.push_back(&call);
    }
    run_listed(call);
}

bool is_running(usearch_outcome_t const* call) {
    std::lock_guard<std::mutex> lock(calls.guard);
    return std::any_of(calls.running.begin(), calls.running.end(),
                       [=](call_t const* running) { return running->handles.front() == call; });
}

void wait_for_calls_using(void const* handle) {
    if (!handle) return;
    auto const uses_handle = [=](call_t const* call) {
        return std::find(call->handles.begin(), call->handles.end(), handle) != call->handles.end();
    };
    std::unique_lock<std::mutex> lock(calls.guard);
    while (std::any_of(calls.running.begin(), calls.running.end(), uses_handle)) {
        util::u32_t const finished_before = calls.finished;
        lock.unlock(); // the running call delists itself under this lock
        serial_atomic_ref<util::u32_t const> const finished {calls.finished};
        while (finished.load(std::memory_order_acquire) == finished_before)
            serial_waiter_t {}(&calls.finished, finished_before, 0u, fu::wait_capped_t {});
        lock.lock();
    }
}

/** Whether the calling thread is inside a call holding @p executor, as its callbacks are. */
static bool runs_holding_call(executor_t const* executor) {
    std::lock_guard<std::mutex> lock(calls.guard);
    return std::any_of(calls.running.begin(), calls.running.end(), [=](call_t const* running) {
        return running->held_executor == executor && running->thread == std::this_thread::get_id();
    });
}

#pragma endregion Calls

/** Every CPU class the C enum names, in value order, as @c src/lib.hpp lists them. */
constexpr usearch_cpu_class_t cpu_classes_k[] {
    usearch_cpu_class_serial_k,          usearch_cpu_class_monoversioned_k,   usearch_cpu_class_intel_haswell_k,
    usearch_cpu_class_intel_sierra_k,    usearch_cpu_class_intel_skylake_k,   usearch_cpu_class_intel_icelake_k,
    usearch_cpu_class_amd_genoa_k,       usearch_cpu_class_intel_sapphire_k,  usearch_cpu_class_intel_granite_k,
    usearch_cpu_class_intel_diamond_k,   usearch_cpu_class_aws_g2_k,          usearch_cpu_class_apple_m2_k,
    usearch_cpu_class_apple_m4_k,        usearch_cpu_class_aws_g5_k,          usearch_cpu_class_nvidia_vera_k,
    usearch_cpu_class_alibaba_c930_k,    usearch_cpu_class_ibm_power10_k,     usearch_cpu_class_wasm32_v128_k,
    usearch_cpu_class_wasm64_extended_k, usearch_cpu_class_loongson_3a6000_k,
};

/** Every GPU class the C enum names, in value order. */
constexpr usearch_gpu_class_t gpu_classes_k[] {
    usearch_gpu_class_nvidia_ampere_k,    usearch_gpu_class_nvidia_ada_k,          usearch_gpu_class_nvidia_hopper_k,
    usearch_gpu_class_nvidia_blackwell_k, usearch_gpu_class_nvidia_blackwellrtx_k, usearch_gpu_class_nvidia_rubin_k,
    usearch_gpu_class_amd_cdna3_k,        usearch_gpu_class_amd_cdna4_k,           usearch_gpu_class_amd_cdna5_k,
    usearch_gpu_class_apple_metal7_k,     usearch_gpu_class_apple_metal9_k,        usearch_gpu_class_apple_metal10_k,
};

/** Every NVMe class the C enum names, in value order. */
constexpr usearch_nvme_class_t nvme_classes_k[] {
    usearch_nvme_class_posix_k,       usearch_nvme_class_linux_aio_k,
    usearch_nvme_class_linux_uring_k, usearch_nvme_class_linux_uring_passthrough_k,
    usearch_nvme_class_linux_spdk_k,  usearch_nvme_class_windows_ioring_k,
};

} // namespace stub
} // namespace usearch
} // namespace unum

extern "C" {

#pragma region Statuses and DTypes

char const* usearch_status_name(usearch_status_t status) {
    switch (status) {
    case usearch_status_success_k: return "success";
    case usearch_status_out_of_memory_k: return "out-of-memory";
    case usearch_status_shape_mismatch_k: return "shape-mismatch";
    case usearch_status_unsupported_layout_k: return "unsupported-layout";
    case usearch_status_unknown_kind_k: return "unknown-kind";
    case usearch_status_read_only_k: return "read-only";
    case usearch_status_io_k: return "io";
    case usearch_status_device_k: return "device";
    case usearch_status_malformed_k: return "malformed";
    case usearch_status_internal_k: return "internal";
    case usearch_status_overflow_k: return "overflow";
    case usearch_status_uninitialized_k: return "uninitialized";
    case usearch_status_config_mismatch_k: return "config-mismatch";
    case usearch_status_contended_k: return "contended";
    case usearch_status_cancelled_k: return "cancelled";
    case usearch_status_unsupported_k: return "unsupported";
    case usearch_status_deferred_k: return "deferred";
    case usearch_status_invalid_argument_k: return "invalid-argument";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_status_from_name(usearch_bytes_view_t name, usearch_status_t* status) {
    for (int code = usearch_status_success_k; code <= usearch_status_invalid_argument_k; ++code)
        if (named(name, usearch_status_name(static_cast<usearch_status_t>(code))))
            return *status = static_cast<usearch_status_t>(code), usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

usearch_status_t usearch_outcome_wait(usearch_outcome_t* outcome) {
    if (!outcome) return usearch_status_invalid_argument_k;
    wait_for_calls_using(outcome);
    serial_atomic_ref<usearch_status_t const> const status {outcome->status};
    usearch_status_t current = status.load(std::memory_order_acquire);
    for (; current == usearch_status_deferred_k; current = status.load(std::memory_order_acquire))
        serial_waiter_t {}(&outcome->status, current, 0u, fu::wait_capped_t {});
    return current;
}

usearch_status_t usearch_outcome_status(usearch_outcome_t* outcome) {
    if (!outcome) return usearch_status_invalid_argument_k;
    return serial_atomic_ref<usearch_status_t const>(outcome->status).load(std::memory_order_acquire);
}

char const* usearch_dtype_name(usearch_dtype_t dtype) {
    switch (dtype) {
    case usearch_dtype_f64_k: return "f64";
    case usearch_dtype_f32_k: return "f32";
    case usearch_dtype_bf16_k: return "bf16";
    case usearch_dtype_f16_k: return "f16";
    case usearch_dtype_e5m2_k: return "e5m2";
    case usearch_dtype_e4m3_k: return "e4m3";
    case usearch_dtype_e3m2_k: return "e3m2";
    case usearch_dtype_e2m3_k: return "e2m3";
    case usearch_dtype_i8_k: return "i8";
    case usearch_dtype_i4x2_k: return "i4x2";
    case usearch_dtype_i32_k: return "i32";
    case usearch_dtype_u8_k: return "u8";
    case usearch_dtype_u4x2_k: return "u4x2";
    case usearch_dtype_u1x8_k: return "u1x8";
    case usearch_dtype_nvfp4_k: return "nvfp4";
    case usearch_dtype_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_dtype_from_name(usearch_bytes_view_t name, usearch_dtype_t* dtype) {
    if (named(name, "unknown")) return *dtype = usearch_dtype_unknown_k, usearch_status_success_k;
    // The enumerators jump over the gaps their families leave, and every gap spells "unrecognized",
    // so a counted walk would read that spelling back as a code naming no dtype.
    usearch_dtype_t const kinds[] = {
        usearch_dtype_f64_k,  usearch_dtype_f32_k,  usearch_dtype_bf16_k, usearch_dtype_f16_k,  usearch_dtype_e5m2_k,
        usearch_dtype_e4m3_k, usearch_dtype_e3m2_k, usearch_dtype_e2m3_k, usearch_dtype_i8_k,   usearch_dtype_i4x2_k,
        usearch_dtype_i32_k,  usearch_dtype_u8_k,   usearch_dtype_u4x2_k, usearch_dtype_u1x8_k, usearch_dtype_nvfp4_k,
    };
    for (usearch_dtype_t const kind : kinds)
        if (named(name, usearch_dtype_name(kind))) return *dtype = kind, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

#pragma endregion Statuses and DTypes

#pragma region Classes and Devices

char const* usearch_cpu_class_name(usearch_cpu_class_t cpu_class) {
    switch (cpu_class) {
    case usearch_cpu_class_serial_k: return "serial";
    case usearch_cpu_class_intel_haswell_k: return "intel-haswell";
    case usearch_cpu_class_intel_sierra_k: return "intel-sierra";
    case usearch_cpu_class_intel_skylake_k: return "intel-skylake";
    case usearch_cpu_class_intel_icelake_k: return "intel-icelake";
    case usearch_cpu_class_amd_genoa_k: return "amd-genoa";
    case usearch_cpu_class_intel_sapphire_k: return "intel-sapphire";
    case usearch_cpu_class_intel_granite_k: return "intel-granite";
    case usearch_cpu_class_intel_diamond_k: return "intel-diamond";
    case usearch_cpu_class_aws_g2_k: return "aws-g2";
    case usearch_cpu_class_apple_m2_k: return "apple-m2";
    case usearch_cpu_class_apple_m4_k: return "apple-m4";
    case usearch_cpu_class_aws_g5_k: return "aws-g5";
    case usearch_cpu_class_nvidia_vera_k: return "nvidia-vera";
    case usearch_cpu_class_alibaba_c930_k: return "alibaba-c930";
    case usearch_cpu_class_ibm_power10_k: return "ibm-power10";
    case usearch_cpu_class_loongson_3a6000_k: return "loongson-3a6000";
    case usearch_cpu_class_wasm32_v128_k: return "wasm32-v128";
    case usearch_cpu_class_wasm64_extended_k: return "wasm64-extended";
    case usearch_cpu_class_monoversioned_k: return "monoversioned";
    case usearch_cpu_class_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_cpu_class_from_name(usearch_bytes_view_t name, usearch_cpu_class_t* cpu_class) {
    if (named(name, "unknown")) return *cpu_class = usearch_cpu_class_unknown_k, usearch_status_success_k;
    for (usearch_cpu_class_t const listed_class : cpu_classes_k)
        if (named(name, usearch_cpu_class_name(listed_class)))
            return *cpu_class = listed_class, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

char const* usearch_gpu_class_name(usearch_gpu_class_t gpu_class) {
    switch (gpu_class) {
    case usearch_gpu_class_nvidia_ampere_k: return "nvidia-ampere";
    case usearch_gpu_class_nvidia_ada_k: return "nvidia-ada";
    case usearch_gpu_class_nvidia_hopper_k: return "nvidia-hopper";
    case usearch_gpu_class_nvidia_blackwell_k: return "nvidia-blackwell";
    case usearch_gpu_class_nvidia_blackwellrtx_k: return "nvidia-blackwellrtx";
    case usearch_gpu_class_nvidia_rubin_k: return "nvidia-rubin";
    case usearch_gpu_class_amd_cdna3_k: return "amd-cdna3";
    case usearch_gpu_class_amd_cdna4_k: return "amd-cdna4";
    case usearch_gpu_class_amd_cdna5_k: return "amd-cdna5";
    case usearch_gpu_class_apple_metal7_k: return "apple-metal7";
    case usearch_gpu_class_apple_metal9_k: return "apple-metal9";
    case usearch_gpu_class_apple_metal10_k: return "apple-metal10";
    case usearch_gpu_class_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_gpu_class_from_name(usearch_bytes_view_t name, usearch_gpu_class_t* gpu_class) {
    if (named(name, "unknown")) return *gpu_class = usearch_gpu_class_unknown_k, usearch_status_success_k;
    for (usearch_gpu_class_t const listed_class : gpu_classes_k)
        if (named(name, usearch_gpu_class_name(listed_class)))
            return *gpu_class = listed_class, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

char const* usearch_gpu_vendor_name(usearch_gpu_vendor_t vendor) {
    switch (vendor) {
    case usearch_gpu_vendor_unknown_k: return "unknown";
    case usearch_gpu_vendor_nvidia_k: return "nvidia";
    case usearch_gpu_vendor_amd_k: return "amd";
    case usearch_gpu_vendor_apple_k: return "apple";
    default: return "unrecognized";
    }
}

void usearch_gpu_devices(usearch_gpu_devices_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (arguments->devices_count) *arguments->devices_count = 0;
}

usearch_status_t usearch_device_from_name(usearch_bytes_view_t name, int32_t* device) {
    // The stand-in lists no device, so every well-formed name is of one it cannot drive.
    util::gpu_device_t named;
    if (!device || util::read_device_name(as_text(name), named).code == util::status_code_t::invalid_argument_k)
        return usearch_status_invalid_argument_k;
    return usearch_status_device_k;
}

char const* usearch_nvme_class_name(usearch_nvme_class_t nvme_class) {
    switch (nvme_class) {
    case usearch_nvme_class_posix_k: return "posix";
    case usearch_nvme_class_linux_aio_k: return "linux-aio";
    case usearch_nvme_class_linux_uring_k: return "linux-uring";
    case usearch_nvme_class_linux_uring_passthrough_k: return "linux-uring-passthrough";
    case usearch_nvme_class_linux_spdk_k: return "linux-spdk";
    case usearch_nvme_class_windows_ioring_k: return "windows-ioring";
    case usearch_nvme_class_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_nvme_class_from_name(usearch_bytes_view_t name, usearch_nvme_class_t* nvme_class) {
    if (named(name, "unknown")) return *nvme_class = usearch_nvme_class_unknown_k, usearch_status_success_k;
    for (usearch_nvme_class_t const listed_class : nvme_classes_k)
        if (named(name, usearch_nvme_class_name(listed_class)))
            return *nvme_class = listed_class, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

char const* usearch_residency_name(usearch_residency_t residency) {
    switch (residency) {
    case usearch_residency_ram_k: return "ram";
    case usearch_residency_vram_k: return "vram";
    case usearch_residency_nvme_k: return "nvme";
    case usearch_residency_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

#pragma endregion Classes and Devices

#pragma region Traversals and Phases

char const* usearch_traversal_name(usearch_traversal_t traversal) {
    switch (traversal) {
    case usearch_traversal_walk_k: return "walk";
    case usearch_traversal_scan_k: return "scan";
    case usearch_traversal_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_traversal_from_name(usearch_bytes_view_t name, usearch_traversal_t* traversal) {
    if (named(name, "unknown")) return *traversal = usearch_traversal_unknown_k, usearch_status_success_k;
    if (named(name, "walk")) return *traversal = usearch_traversal_walk_k, usearch_status_success_k;
    if (named(name, "scan")) return *traversal = usearch_traversal_scan_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

char const* usearch_phase_name(usearch_phase_t phase) {
    switch (phase) {
    case usearch_phase_none_k: return "none";
    case usearch_phase_copy_k: return "copy";
    case usearch_phase_build_k: return "build";
    case usearch_phase_partition_k: return "partition";
    case usearch_phase_scatter_k: return "scatter";
    case usearch_phase_health_k: return "health";
    case usearch_phase_heal_k: return "heal";
    case usearch_phase_hubs_k: return "hubs";
    case usearch_phase_gather_k: return "gather";
    case usearch_phase_restitch_k: return "restitch";
    case usearch_phase_reach_k: return "reach";
    case usearch_phase_write_k: return "write";
    case usearch_phase_done_k: return "done";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_phase_from_name(usearch_bytes_view_t name, usearch_phase_t* phase) {
    if (named(name, "none")) return *phase = usearch_phase_none_k, usearch_status_success_k;
    if (named(name, "copy")) return *phase = usearch_phase_copy_k, usearch_status_success_k;
    if (named(name, "build")) return *phase = usearch_phase_build_k, usearch_status_success_k;
    if (named(name, "partition")) return *phase = usearch_phase_partition_k, usearch_status_success_k;
    if (named(name, "scatter")) return *phase = usearch_phase_scatter_k, usearch_status_success_k;
    if (named(name, "health")) return *phase = usearch_phase_health_k, usearch_status_success_k;
    if (named(name, "heal")) return *phase = usearch_phase_heal_k, usearch_status_success_k;
    if (named(name, "hubs")) return *phase = usearch_phase_hubs_k, usearch_status_success_k;
    if (named(name, "gather")) return *phase = usearch_phase_gather_k, usearch_status_success_k;
    if (named(name, "restitch")) return *phase = usearch_phase_restitch_k, usearch_status_success_k;
    if (named(name, "reach")) return *phase = usearch_phase_reach_k, usearch_status_success_k;
    if (named(name, "write")) return *phase = usearch_phase_write_k, usearch_status_success_k;
    if (named(name, "done")) return *phase = usearch_phase_done_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

char const* usearch_refine_verdict_name(usearch_refine_verdict_t verdict) {
    switch (verdict) {
    case usearch_refine_verdict_none_k: return "none";
    case usearch_refine_verdict_improved_k: return "improved";
    case usearch_refine_verdict_converged_k: return "converged";
    case usearch_refine_verdict_stalled_k: return "stalled";
    case usearch_refine_verdict_stopped_k: return "stopped";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_refine_verdict_from_name(usearch_bytes_view_t name, usearch_refine_verdict_t* verdict) {
    if (named(name, "none")) return *verdict = usearch_refine_verdict_none_k, usearch_status_success_k;
    if (named(name, "improved")) return *verdict = usearch_refine_verdict_improved_k, usearch_status_success_k;
    if (named(name, "converged")) return *verdict = usearch_refine_verdict_converged_k, usearch_status_success_k;
    if (named(name, "stalled")) return *verdict = usearch_refine_verdict_stalled_k, usearch_status_success_k;
    if (named(name, "stopped")) return *verdict = usearch_refine_verdict_stopped_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

char const* usearch_load_path_name(usearch_load_path_t load_path) {
    switch (load_path) {
    case usearch_load_path_none_k: return "none";
    case usearch_load_path_host_copy_k: return "host-copy";
    case usearch_load_path_cufile_k: return "cufile";
    default: return "unrecognized";
    }
}

char const* usearch_predicate_cost_name(usearch_predicate_cost_t cost) {
    switch (cost) {
    case usearch_predicate_cost_cheap_k: return "cheap";
    case usearch_predicate_cost_expensive_k: return "expensive";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_predicate_cost_from_name(usearch_bytes_view_t name, usearch_predicate_cost_t* cost) {
    if (named(name, "cheap")) return *cost = usearch_predicate_cost_cheap_k, usearch_status_success_k;
    if (named(name, "expensive")) return *cost = usearch_predicate_cost_expensive_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

#pragma endregion Traversals and Phases

#pragma region Executors

void usearch_executor_for_ram(usearch_executor_for_ram_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, usearch_status_invalid_argument_k, "The call needs an output for the executor",
                  outcome))
        return;
    *arguments->executor = nullptr;
    if (reject_ceiling(arguments->cpu_class_ceiling, outcome)) return;
    usearch_executor_handle_t* const executor = new (std::nothrow) usearch_executor_handle_t {};
    if (reject_if(!executor, usearch_status_out_of_memory_k, "The executor could not be allocated", outcome)) return;
    if (arguments->threads) executor->threads = arguments->threads;
    *arguments->executor = executor;
}

void usearch_executor_for_vram(usearch_executor_for_vram_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, usearch_status_invalid_argument_k, "The call needs an output for the executor",
                  outcome))
        return;
    *arguments->executor = nullptr;
    if (reject_ceiling(arguments->gpu_class_ceiling, outcome)) return;
    usearch_vram_options_t const& vram = arguments->vram;
    bool const named = vram.devices && vram.devices_count;
    if (reject_if(arguments->streams && !named, usearch_status_invalid_argument_k,
                  "Streams pair with the devices named beside them", outcome))
        return;
    // One stream per device drives every shard there, so a second would go unused.
    for (std::size_t later = 1; arguments->streams && named && later != vram.devices_count; ++later)
        for (std::size_t earlier = 0; earlier != later; ++earlier)
            if (reject_if(vram.devices[earlier] == vram.devices[later], usearch_status_invalid_argument_k,
                          "Each adopted stream needs its own device", outcome))
                return;
    propagate_error(usearch_status_device_k, outcome, "This build has no GPU backends");
}

void usearch_executor_for_nvme(usearch_executor_for_nvme_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, usearch_status_invalid_argument_k, "The call needs an output for the executor",
                  outcome))
        return;
    *arguments->executor = nullptr;
    if (reject_if(arguments->nvme.paths_count && !arguments->nvme.paths, usearch_status_invalid_argument_k,
                  "The paths must name storage", outcome) ||
        reject_ceiling(arguments->cpu_class_ceiling, outcome))
        return;
    if (reject_if(arguments->nvme_class != usearch_nvme_class_unknown_k &&
                      std::ranges::count(nvme_classes_k, arguments->nvme_class) == 0,
                  usearch_status_invalid_argument_k, "Unknown NVMe class", outcome))
        return;
    if (reject_if(arguments->nvme_class == usearch_nvme_class_linux_spdk_k, usearch_status_unsupported_k,
                  "This build holds no SPDK", outcome))
        return;
    // A checkpoint from storage is mapped and read on the host, so this executor is the RAM one.
    usearch_executor_handle_t* const executor = new (std::nothrow) usearch_executor_handle_t {};
    if (reject_if(!executor, usearch_status_out_of_memory_k, "The executor could not be allocated", outcome)) return;
    if (arguments->threads) executor->threads = arguments->threads;
    *arguments->executor = executor;
}

char const* usearch_mood_name(usearch_mood_t mood) {
    switch (mood) {
    case usearch_mood_parked_k: return "parked";
    case usearch_mood_spinning_k: return "spinning";
    default: return "unrecognized";
    }
}

usearch_status_t usearch_mood_from_name(usearch_bytes_view_t name, usearch_mood_t* mood) {
    if (named(name, "parked")) return *mood = usearch_mood_parked_k, usearch_status_success_k;
    if (named(name, "spinning")) return *mood = usearch_mood_spinning_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

void usearch_executor_drain(usearch_executor_drain_t* arguments) {
    // Every call is final when it returns, so nothing waits behind a drain.
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(arguments->mood != usearch_mood_parked_k && arguments->mood != usearch_mood_spinning_k,
                  usearch_status_invalid_argument_k, "Unknown mood", outcome))
        return;
    reject_closed(arguments->executor, outcome);
}

/* Every executor of the stub computes on host threads, as it opens no device, so none drives a
 * stream */

void usearch_executor_stream(usearch_executor_stream_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (arguments->stream) *arguments->stream = nullptr;
    if (reject_if(!arguments->executor, usearch_status_uninitialized_k, "The executor must not be null", outcome) ||
        reject_if(!arguments->stream, usearch_status_invalid_argument_k, "The call needs an output for the stream",
                  outcome))
        return;
    propagate_error(usearch_status_unsupported_k, outcome, "A host executor drives no stream");
}

void usearch_executor_follow(usearch_executor_follow_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, usearch_status_uninitialized_k, "The executor must not be null", outcome) ||
        reject_if(!arguments->event == !arguments->stream, usearch_status_invalid_argument_k,
                  "The call needs either an event or a stream to follow", outcome))
        return;
    propagate_error(usearch_status_unsupported_k, outcome, "A host executor drives no stream");
}

void usearch_executor_accepts(usearch_executor_accepts_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->executor, usearch_status_uninitialized_k, "The executor must not be null", outcome))
        return;
    propagate_error(usearch_status_unsupported_k, outcome, "A host executor drives no stream");
}

/** Refuses every later call on @p executor and waits out the one it holds; @c NULL and repeats do
 *  nothing. */
static void close_executor(usearch_executor_t executor) {
    if (!executor || serial_atomic_ref<util::u32_t> {executor->closed}.exchange(1, std::memory_order_seq_cst)) return;
    wait_for_calls_using(executor);
}

void usearch_executor_close(usearch_executor_close_t* arguments) {
    if (reject_if(arguments->executor && runs_holding_call(arguments->executor), usearch_status_contended_k,
                  "A callback cannot close its executor", arguments->outcome))
        return;
    close_executor(arguments->executor);
    propagate_error(usearch_status_success_k, arguments->outcome, nullptr);
}

void usearch_executor_free(usearch_executor_t executor) {
    if (!executor) return;
    close_executor(executor);
    delete executor;
}

#pragma endregion Executors

#pragma region Arenas

void usearch_arena_init(usearch_arena_init_t* arguments) {
    deferred_outcome_t outcome(arguments->outcome);
    if (reject_if(!arguments->arena, usearch_status_invalid_argument_k, "The call needs an output for the arena",
                  outcome))
        return;
    *arguments->arena = nullptr;
    // Every stand-in executor computes on the host, so every arena is host pages whoever made it.
    if (reject_closed(arguments->executor, outcome)) return;
    switch (util::stored_enum_value(arguments->residency)) {
    case usearch_residency_unknown_k:
        if (reject_if(arguments->executor, usearch_status_invalid_argument_k,
                      "An executor's arena must name its residency, RAM or VRAM", outcome))
            return;
        break;
    case usearch_residency_ram_k: break;
    case usearch_residency_vram_k:
        return propagate_error(usearch_status_device_k, outcome, "Only a VRAM executor makes an arena in VRAM");
    default: return propagate_error(usearch_status_invalid_argument_k, outcome, "An arena lives in RAM or VRAM");
    }
    usearch_arena_handle_t* const arena = new (std::nothrow) usearch_arena_handle_t {};
    if (reject_if(!arena, usearch_status_out_of_memory_k, "The arena could not be allocated", outcome)) return;
    arena->executor = arguments->executor;
    *arguments->arena = arena;
}

/** Waits out the calls using @p arena , then releases its memory. */
static void release_arena_memory(usearch_arena_handle_t& arena) {
    serial_atomic_ref<util::u32_t> {arena.closed}.store(1, std::memory_order_seq_cst);
    wait_for_calls_using(&arena);
    arena.memory.reset();
}

void usearch_arena_close(usearch_arena_close_t* arguments) {
    usearch_arena_t const arena = arguments->arena;
    if (!arena) return propagate_error(usearch_status_success_k, arguments->outcome, nullptr);
    // Held to the end under its own outcome, so a second close returns once the memory is gone
    usearch_outcome_t const closing {};
    serial_atomic_ref<usearch_outcome_t const*> const holder(arena->holder);
    while (!hold_arena(arena, &closing))
        if (usearch_outcome_t const* const held = holder.load(std::memory_order_relaxed))
            serial_waiter_t {}(&arena->holder, held, 0u, fu::wait_capped_t {});
    bool const released = closed(*arena), refuses = !released && outputs_held(arena);
    if (!released && !refuses) release_arena_memory(*arena);
    release_arena(arena, &closing);
    propagate_error(refuses ? usearch_status_contended_k : usearch_status_success_k, arguments->outcome,
                    "The arena's outputs are held");
}

void usearch_arena_free(usearch_arena_t arena) {
    if (!arena) return;
    release_arena_memory(*arena);
    delete arena;
}

void usearch_arena_hold_outputs(usearch_arena_hold_outputs_t* arguments) {
    usearch_arena_t const arena = arguments->arena;
    usearch_outcome_t* const outcome = arguments->outcome;
    if (reject_if(!arena, usearch_status_uninitialized_k, "The arena must not be null", outcome)) return;
    serial_atomic_ref<util::u32_t> holds {arena->holds};
    util::u32_t counted = holds.load(std::memory_order_relaxed);
    do
        if (reject_if(counted == (std::numeric_limits<util::u32_t>::max)(), usearch_status_overflow_k,
                      "The arena's outputs are held too often", outcome))
            return;
    // A plain fetch_add would wrap past the most holds, back to none
    while (!holds.compare_exchange_weak(counted, counted + 1, std::memory_order_seq_cst, std::memory_order_relaxed));
    // Counted, then the holder, then the close, as a close lets go of the arena only once it closed
    bool const held = serial_atomic_ref<usearch_outcome_t const*>(arena->holder).load(std::memory_order_seq_cst);
    bool const refused = closed(*arena);
    if (held || refused) usearch_arena_release_outputs(arena);
    if (reject_if(refused, usearch_status_uninitialized_k, "The arena is closed", outcome) ||
        reject_if(held, usearch_status_contended_k, "The arena serves another call", outcome))
        return;
    propagate_error(usearch_status_success_k, outcome, nullptr);
}

void usearch_arena_release_outputs(usearch_arena_t arena) {
    if (!arena) return;
    serial_atomic_ref<util::u32_t> holds {arena->holds};
    util::u32_t counted = holds.load(std::memory_order_relaxed);
    do
        if (!counted) return;
    // A plain fetch_sub would wrap where nothing is held
    while (!holds.compare_exchange_weak(counted, counted - 1, std::memory_order_release, std::memory_order_relaxed));
}

uint64_t usearch_arena_generation(usearch_arena_t arena) {
    return arena ? serial_atomic_ref<util::u64_t>(arena->generation).load(std::memory_order_relaxed) : 0;
}

usearch_residency_t usearch_arena_residency(usearch_arena_t arena) {
    return arena ? usearch_residency_ram_k : usearch_residency_unknown_k;
}

usearch_residency_t usearch_executor_residency(usearch_executor_t) { return usearch_residency_ram_k; }

void usearch_arena_device(usearch_arena_t arena, int32_t* device_type, int64_t* device_id) {
    arrow_device_t const device = arena ? arena->arrow_device : arrow_device_t {};
    *device_type = device.type;
    *device_id = device.ordinal;
}

#pragma endregion Arenas

#pragma region Probes

void usearch_version(int* major, int* minor, int* patch) {
    if (major) *major = USEARCH_VERSION_MAJOR;
    if (minor) *minor = USEARCH_VERSION_MINOR;
    if (patch) *patch = USEARCH_VERSION_PATCH;
}

char const* usearch_version_name(void) { return USEARCH_VERSION_NAME; }

size_t usearch_capabilities_compiled(char* names, size_t capacity) {
    if (!capacity) return 0;
    size_t const length = std::string_view {"serial"}.copy(names, capacity - 1);
    names[length] = '\0';
    return length;
}

uint64_t usearch_dense_dtypes_compiled(void) { return dense_dtypes_compiled_k; }

/** The stand-in scores Chamfer and Hausdorff alone, so every build leaves the transport and ordered
 *  kinds out. */
uint64_t usearch_shapes_metrics_compiled(void) {
    return shapes_metrics_compiled_k & ((std::uint64_t {1} << usearch_shapes_metric_chamfer_k) |
                                        (std::uint64_t {1} << usearch_shapes_metric_hausdorff_k));
}

/** The widths of the stand-in's shapes indexes, none where it scores no shapes metric. */
uint64_t usearch_shapes_dtypes_compiled(void) {
    return usearch_shapes_metrics_compiled() ? shapes_dtypes_compiled_k : 0;
}

uint64_t usearch_sequence_metrics_compiled(void) { return sequence_metrics_compiled_k; }
uint64_t usearch_geospatial_relations_compiled(void) { return geospatial_relations_compiled_k; }

size_t usearch_capabilities_available(char* names, size_t capacity) {
    return usearch_capabilities_compiled(names, capacity);
}

#pragma endregion Probes

} // extern "C"
