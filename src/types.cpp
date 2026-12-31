/**
 *  @file src/types.cpp
 *  @author Ash Vardanian
 *  @date August 27, 2026
 *  @brief The library-wide probes of the C interface.
 *
 *  The functions that take no handle and cannot fail: what version this is, which kernel
 *  families it was compiled with, which of those the machine in front of it can run, and the
 *  canonical spelling of every closed set - a lookup back walks the same table, so the two
 *  directions never disagree. They live apart from any modality because every modality reports
 *  the same answer.
 *
 *  A handle's own @c capabilities is a narrower question - what dispatch picked for the geometry
 *  that handle froze - and each modality answers that one for itself.
 */

#include <string_view> // `std::string_view` - a name compared without a terminator

#include <numkong/numkong.h> // `nk_capability_t`, `nk_capabilities_name` - what a CPU offers

#include "usearch/types.h" // `usearch_status_name`, `usearch_dtype_name` - the names defined here

#include "lib.hpp" // `cpu_ladder_t`, `compiled_capabilities`, `newest_capabilities`, `pick_cpu_ceiling` - CPU classes

/* CMake reads the name off VERSION, so a candidate's suffix reaches it; the macros keep numbers. */
#if !defined(USEARCH_VERSION_NAME)
#error "USEARCH_VERSION_NAME comes from VERSION through the build"
#endif

/** @brief Whether @p name spells @p spelling exactly, with no terminator assumed on either side. */
static bool named(usearch_bytes_view_t name, char const* spelling) noexcept {
    return std::string_view {reinterpret_cast<char const*>(name.data), name.length} == spelling;
}

extern "C" {

USEARCH_EXPORT char const* usearch_status_name(usearch_status_t status) {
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

USEARCH_EXPORT usearch_status_t usearch_status_from_name(usearch_bytes_view_t name, usearch_status_t* status) {
    for (int code = usearch_status_success_k; code <= usearch_status_invalid_argument_k; ++code)
        if (named(name, usearch_status_name(static_cast<usearch_status_t>(code))))
            return *status = static_cast<usearch_status_t>(code), usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

USEARCH_EXPORT char const* usearch_dtype_name(usearch_dtype_t dtype) {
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

USEARCH_EXPORT usearch_status_t usearch_dtype_from_name(usearch_bytes_view_t name, usearch_dtype_t* dtype) {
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

USEARCH_EXPORT char const* usearch_cpu_class_name(usearch_cpu_class_t cpu_class) {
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

USEARCH_EXPORT usearch_status_t usearch_cpu_class_from_name(usearch_bytes_view_t name, usearch_cpu_class_t* cpu_class) {
    if (named(name, "unknown")) return *cpu_class = usearch_cpu_class_unknown_k, usearch_status_success_k;
    for (usearch_cpu_class_t const listed_class : cpu_classes_k)
        if (named(name, usearch_cpu_class_name(listed_class)))
            return *cpu_class = listed_class, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

USEARCH_EXPORT char const* usearch_gpu_class_name(usearch_gpu_class_t gpu_class) {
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

USEARCH_EXPORT usearch_status_t usearch_gpu_class_from_name(usearch_bytes_view_t name, usearch_gpu_class_t* gpu_class) {
    if (named(name, "unknown")) return *gpu_class = usearch_gpu_class_unknown_k, usearch_status_success_k;
    for (usearch_gpu_class_t const listed_class : gpu_classes_k)
        if (named(name, usearch_gpu_class_name(listed_class)))
            return *gpu_class = listed_class, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

USEARCH_EXPORT char const* usearch_gpu_vendor_name(usearch_gpu_vendor_t vendor) {
    switch (vendor) {
    case usearch_gpu_vendor_unknown_k: return "unknown";
    case usearch_gpu_vendor_nvidia_k: return "nvidia";
    case usearch_gpu_vendor_amd_k: return "amd";
    case usearch_gpu_vendor_apple_k: return "apple";
    default: return "unrecognized";
    }
}

USEARCH_EXPORT char const* usearch_nvme_class_name(usearch_nvme_class_t nvme_class) {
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

USEARCH_EXPORT usearch_status_t usearch_nvme_class_from_name(usearch_bytes_view_t name,
                                                             usearch_nvme_class_t* nvme_class) {
    if (named(name, "unknown")) return *nvme_class = usearch_nvme_class_unknown_k, usearch_status_success_k;
    for (usearch_nvme_class_t const listed_class : nvme_classes_k)
        if (named(name, usearch_nvme_class_name(listed_class)))
            return *nvme_class = listed_class, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

USEARCH_EXPORT char const* usearch_residency_name(usearch_residency_t residency) {
    switch (residency) {
    case usearch_residency_ram_k: return "ram";
    case usearch_residency_vram_k: return "vram";
    case usearch_residency_nvme_k: return "nvme";
    case usearch_residency_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

USEARCH_EXPORT char const* usearch_traversal_name(usearch_traversal_t traversal) {
    switch (traversal) {
    case usearch_traversal_walk_k: return "walk";
    case usearch_traversal_scan_k: return "scan";
    case usearch_traversal_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

USEARCH_EXPORT usearch_status_t usearch_traversal_from_name(usearch_bytes_view_t name, usearch_traversal_t* traversal) {
    if (named(name, "unknown")) return *traversal = usearch_traversal_unknown_k, usearch_status_success_k;
    if (named(name, "walk")) return *traversal = usearch_traversal_walk_k, usearch_status_success_k;
    if (named(name, "scan")) return *traversal = usearch_traversal_scan_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

USEARCH_EXPORT char const* usearch_phase_name(usearch_phase_t phase) {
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

USEARCH_EXPORT usearch_status_t usearch_phase_from_name(usearch_bytes_view_t name, usearch_phase_t* phase) {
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

USEARCH_EXPORT char const* usearch_refine_verdict_name(usearch_refine_verdict_t verdict) {
    switch (verdict) {
    case usearch_refine_verdict_none_k: return "none";
    case usearch_refine_verdict_improved_k: return "improved";
    case usearch_refine_verdict_converged_k: return "converged";
    case usearch_refine_verdict_stalled_k: return "stalled";
    case usearch_refine_verdict_stopped_k: return "stopped";
    default: return "unrecognized";
    }
}

USEARCH_EXPORT usearch_status_t usearch_refine_verdict_from_name(usearch_bytes_view_t name,
                                                                 usearch_refine_verdict_t* verdict) {
    if (named(name, "none")) return *verdict = usearch_refine_verdict_none_k, usearch_status_success_k;
    if (named(name, "improved")) return *verdict = usearch_refine_verdict_improved_k, usearch_status_success_k;
    if (named(name, "converged")) return *verdict = usearch_refine_verdict_converged_k, usearch_status_success_k;
    if (named(name, "stalled")) return *verdict = usearch_refine_verdict_stalled_k, usearch_status_success_k;
    if (named(name, "stopped")) return *verdict = usearch_refine_verdict_stopped_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

USEARCH_EXPORT char const* usearch_load_path_name(usearch_load_path_t load_path) {
    switch (load_path) {
    case usearch_load_path_none_k: return "none";
    case usearch_load_path_host_copy_k: return "host-copy";
    case usearch_load_path_cufile_k: return "cufile";
    default: return "unrecognized";
    }
}

USEARCH_EXPORT char const* usearch_predicate_cost_name(usearch_predicate_cost_t cost) {
    switch (cost) {
    case usearch_predicate_cost_cheap_k: return "cheap";
    case usearch_predicate_cost_expensive_k: return "expensive";
    default: return "unrecognized";
    }
}

USEARCH_EXPORT usearch_status_t usearch_predicate_cost_from_name(usearch_bytes_view_t name,
                                                                 usearch_predicate_cost_t* cost) {
    if (named(name, "cheap")) return *cost = usearch_predicate_cost_cheap_k, usearch_status_success_k;
    if (named(name, "expensive")) return *cost = usearch_predicate_cost_expensive_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

USEARCH_EXPORT char const* usearch_mood_name(usearch_mood_t mood) {
    switch (mood) {
    case usearch_mood_parked_k: return "parked";
    case usearch_mood_spinning_k: return "spinning";
    default: return "unrecognized";
    }
}

USEARCH_EXPORT usearch_status_t usearch_mood_from_name(usearch_bytes_view_t name, usearch_mood_t* mood) {
    if (named(name, "parked")) return *mood = usearch_mood_parked_k, usearch_status_success_k;
    if (named(name, "spinning")) return *mood = usearch_mood_spinning_k, usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

USEARCH_EXPORT void usearch_version(int* major, int* minor, int* patch) {
    *major = USEARCH_VERSION_MAJOR, *minor = USEARCH_VERSION_MINOR, *patch = USEARCH_VERSION_PATCH;
}

USEARCH_EXPORT char const* usearch_version_name(void) { return USEARCH_VERSION_NAME; }

USEARCH_EXPORT size_t usearch_capabilities_compiled(char* names, size_t capacity) {
    return nk_capabilities_name(compiled_capabilities(cpu_ladder_t {}), names, capacity);
}

USEARCH_EXPORT uint64_t usearch_dense_dtypes_compiled(void) { return dense_dtypes_compiled_k; }
USEARCH_EXPORT uint64_t usearch_shapes_metrics_compiled(void) { return shapes_metrics_compiled_k; }
USEARCH_EXPORT uint64_t usearch_shapes_dtypes_compiled(void) { return shapes_dtypes_compiled_k; }
USEARCH_EXPORT uint64_t usearch_sequence_metrics_compiled(void) { return sequence_metrics_compiled_k; }
USEARCH_EXPORT uint64_t usearch_geospatial_relations_compiled(void) { return geospatial_relations_compiled_k; }

USEARCH_EXPORT size_t usearch_capabilities_available(char* names, size_t capacity) {
    auto const [ceiling, status] = pick_cpu_ceiling(usearch_cpu_class_unknown_k);
    nk_capability_t const reached = succeeded(status) ? newest_capabilities(cpu_ladder_t {}, ceiling) : 0;
    return nk_capabilities_name(reached, names, capacity);
}

} // extern "C"
