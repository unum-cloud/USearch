/**
 *  @file src/executor.cpp
 *  @author Ash Vardanian
 *  @date August 14, 2026
 *  @brief The executor, arena and outcome verbs every modality shares, as one forward apiece, kept
 *      apart from the dense exports so a core replacing those still links them.
 */
#include "executor.cuh" // `serve_arena_init`, `serve_gpu_devices`, `device_from_name` - the bodies of the verbs

extern "C" {

USEARCH_EXPORT usearch_status_t usearch_outcome_wait(usearch_outcome_t* outcome) {
    return host_outcome_verbs().wait(outcome);
}

USEARCH_EXPORT usearch_status_t usearch_outcome_status(usearch_outcome_t* outcome) {
    return host_outcome_verbs().load(outcome);
}

USEARCH_EXPORT void usearch_arena_init(usearch_arena_init_t* arguments) { run_alone<&serve_arena_init>(arguments); }

USEARCH_EXPORT usearch_status_t usearch_arena_close(usearch_arena_t arena) { return close_arena(arena); }

USEARCH_EXPORT void usearch_arena_free(usearch_arena_t arena) { free_arena(arena); }

USEARCH_EXPORT usearch_status_t usearch_arena_export_open(usearch_arena_t arena) { return open_arena_export(arena); }

USEARCH_EXPORT void usearch_arena_export_close(usearch_arena_t arena) { close_arena_export(arena); }

USEARCH_EXPORT uint64_t usearch_arena_generation(usearch_arena_t arena) { return arena ? arena_generation(*arena) : 0; }

USEARCH_EXPORT usearch_residency_t usearch_arena_residency(usearch_arena_t arena) {
    return arena ? arena->outputs_residency : usearch_residency_unknown_k;
}

USEARCH_EXPORT usearch_residency_t usearch_executor_residency(usearch_executor_t executor) {
    return executor ? executor->computes_in : usearch_residency_ram_k;
}

USEARCH_EXPORT void usearch_arena_export_device(usearch_arena_t arena, int32_t* device_type, int64_t* device_id) {
    arrow_device_t const device = arena ? arena->arrow_device : arrow_device_t {};
    *device_type = device.type;
    *device_id = device.ordinal;
}

USEARCH_EXPORT void usearch_executor_for_ram(usearch_executor_for_ram_t* arguments) {
    run_alone<&serve_executor_for_ram>(arguments);
}

USEARCH_EXPORT void usearch_executor_for_vram(usearch_executor_for_vram_t* arguments) {
    run_alone<&serve_executor_for_vram>(arguments);
}

USEARCH_EXPORT void usearch_gpu_devices(usearch_gpu_devices_t* arguments) { run_alone<&serve_gpu_devices>(arguments); }

USEARCH_EXPORT usearch_status_t usearch_device_from_name(usearch_bytes_view_t name, int32_t* device) {
    return device_from_name(name, device);
}

USEARCH_EXPORT void usearch_executor_for_nvme(usearch_executor_for_nvme_t* arguments) {
    run_alone<&serve_executor_for_nvme>(arguments);
}

USEARCH_EXPORT void usearch_executor_drain(usearch_executor_drain_t* arguments) {
    run_alone<&serve_executor_drain>(arguments);
}

USEARCH_EXPORT void usearch_executor_stream(usearch_executor_stream_t* arguments) {
    run_alone<&serve_executor_stream>(arguments);
}

USEARCH_EXPORT void usearch_executor_follow(usearch_executor_follow_t* arguments) {
    run_alone<&serve_executor_follow>(arguments);
}

USEARCH_EXPORT void usearch_executor_accepts(usearch_executor_accepts_t* arguments) {
    run_alone<&serve_executor_accepts>(arguments);
}

USEARCH_EXPORT void usearch_executor_close(usearch_executor_t executor) { close_executor(executor); }

USEARCH_EXPORT void usearch_executor_free(usearch_executor_t executor) { free_executor(executor); }

} // extern "C"
