/**
 *  @file src/dense_index.cuh
 *  @author Ash Vardanian
 *  @date August 14, 2026
 *  @brief The dense modality's C surface: the handle owning one picked variant through its
 *      residency's verb table, the ladders that pick it, and every verb's body as one visit over
 *      five residencies apiece, which @c dense_index.cpp exports.
 *
 *  Compiled by the host compiler at the baseline, with @c USEARCH_TARGET_<CLASS> naming the class
 *  units the build compiled. It includes no tower: each class unit compiles its variants into
 *  residency tables, and a ladder walks the classes newest first, asking each one's table for the
 *  dtype, the serial floor last. The variants' bodies compile in the class units, never here.
 */
#pragma once

#include <cassert> // `assert` - the CPU casts never refuse

#include <initializer_list> // `std::initializer_list` - the inputs a call checks against its arena
#include <span>             // `std::span` - key batches crossing the ABI
#include <string_view>      // `std::string_view` - checkpoint paths
#include <type_traits>      // `std::is_same_v` - the residency options' host allocator
#include <utility>          // `std::move` - a submitted call's device claim
#include <variant>          // `std::variant`, `std::visit` - one of several executors or kinds

#include <forkunion/forkunion.h> // `fu_topology_new` - the executor factories' discovery
#include <forkunion/atomics.hpp> // `fu::standard_atomic_ref` - the cursors' busy bits
#include <forkunion/locks.hpp>   // `fu::spin_mutex` - the ticks' lock
#include <numkong/cast.h>        // `nk_cast_best` - converting foreign dtype rows at the boundary

#include "dense_punned.cuh"                  // `punned_dense_index`, `dense_verbs` - the erased index
#include "usearch/utilities/nvme_walks.hpp"  // `nvme_read_metadata` - an NVMe view's own header read
#include "usearch/utilities/ram_device.hpp"  // `forkunion_allocator`, `no_memory_domain_k` - the handles' host tables
#include "usearch/utilities/vram_device.hpp" // `gpu_devices` - any vendor's GPUs

#pragma region Sharded Index

namespace util = unum::usearch::utilities;

/** The verb table of every residency, one of which a handle holds. */
using dense_variant_tables_t =
    std::variant<dense_verbs<vendored_residency_t::ram_k> const*, dense_verbs<vendored_residency_t::nvme_k> const*,
                 dense_verbs<vendored_residency_t::vram_nvidia_k> const*,
                 dense_verbs<vendored_residency_t::vram_amd_k> const*,
                 dense_verbs<vendored_residency_t::vram_apple_k> const*>;

/**
 *  @brief The one dynamically-typed dense index every binding consumes: the variant picked once at
 *      construction, plus the geometry metadata no shard answers.
 *
 *  Variants exist per wired @c (dtype,class) pair whose kits a class unit compiles, never the full
 *  cross product; each keeps its metric as a runtime field, since only the distance epilogue reads
 *  it. The VRAM residencies come per GPU vendor the build holds, and the read-only NVMe residency
 *  wherever a CPU class picks a kit of its own.
 */
struct usearch_dense_index_handle_t {

    /** The variant picked once at construction: its residency's verb table, and the index it
     *  serves, which only that table's entries cast back to their type. */
    dense_variant_tables_t tables;
    void* index = nullptr;

    /** The calls naming the handle, its plans as children, and its close. */
    fu::lifetime_t lifetime;

    usearch_dense_index_handle_t(dense_variant_tables_t picked, void* created) noexcept
        : tables(picked), index(created) {}
    usearch_dense_index_handle_t(usearch_dense_index_handle_t const&) = delete;
    usearch_dense_index_handle_t& operator=(usearch_dense_index_handle_t const&) = delete;
    ~usearch_dense_index_handle_t() noexcept { [[maybe_unused]] util::status_t const released = release(); }

    /** Destroys the index, keeping the shell that refuses later calls, and answers whether its
     *  devices finished; the close does it once. */
    util::status_t release() noexcept {
        util::status_t released;
        if (index)
            visit_tables([&](auto const* verbs) noexcept { released = verbs->destroy(std::exchange(index, nullptr)); },
                         tables);
        return released;
    }
};

/** Owns a handle until the call making it hands it out, for the free to adopt again. */
using dense_index_ptr_t = util::allocated_pointer<usearch_dense_index_handle_t, st::default_allocator_t>;

#pragma endregion Sharded Index

#pragma region Construction

/** Appends one RAM shard per memory domain a RAM init or load names - or one per allocatable
 *  domain of a transient topology when it names none, so a bare init still spans the machine. */
template <vendored_residency_t residency_, typename arguments_type_>
    requires requires(arguments_type_ const& arguments) { arguments.ram; }
inline static util::status_t place_shards(punned_dense_index<residency_> const& punned,
                                          arguments_type_ const& arguments) noexcept {
    usearch_ram_options_t const& ram = arguments.ram;
    punned.verbs.bound_shards(punned.index, arguments.shard_capacity);
    auto const emplace = [&](fu_memory_domain_id_t domain) noexcept {
        return punned.verbs.emplace(punned.index, ram_residency_k, domain);
    };
    if (!ram.memory_domains || !ram.memory_domains_count) return emplace_on_every_domain(emplace);
    for (std::size_t position = 0; position != ram.memory_domains_count; ++position)
        if (util::status_t const placed = emplace(static_cast<fu_memory_domain_id_t>(ram.memory_domains[position]));
            failed(placed))
            return placed;
    return util::status_code_t::success_k;
}

/** Where an NVMe view's parts come from: the checkpoint, and one device or directory per part when
 *  any is named. */
struct nvme_placement_t {
    std::string_view path;
    std::span<std::string_view const> paths;

    /** The newest class the view may dispatch as; @c usearch_cpu_class_unknown_k sets none. */
    usearch_cpu_class_t cpu_class_ceiling = usearch_cpu_class_unknown_k;

    /** The bytes a key table may take on the executor's memory domain; zero holds none. */
    std::size_t key_table_limit = 0;

    /** The executor a key table fills on; null when the call names none. */
    nvme_executor_t* executor = nullptr;
};

/** Opens every part of the checkpoint @p nvme names, served in place, keys held when asked. */
template <vendored_residency_t residency_>
inline static util::status_t place_shards(punned_dense_index<residency_> const& punned,
                                          nvme_placement_t const& nvme) noexcept {
    return punned.verbs.view(punned.index, nvme.path, nvme.paths, nvme.key_table_limit, nvme.executor);
}

/** Where a loaded NVMe index's parts come from: the manifest alone, each part served where it
 *  points, since the index rewrites the manifest naming them. */
struct nvme_load_placement_t {
    std::string_view path;

    /** The newest class the index may dispatch as; @c usearch_cpu_class_unknown_k sets none. */
    usearch_cpu_class_t cpu_class_ceiling = usearch_cpu_class_unknown_k;

    /** The bytes a key table may take on the executor's memory domain; zero holds none. */
    std::size_t key_table_limit = 0;

    /** The executor a key table fills on; null when the call names none. */
    nvme_executor_t* executor = nullptr;
};

/** Opens the manifest @p nvme names as a writable index, keys held when asked. */
template <vendored_residency_t residency_>
inline static util::status_t place_shards(punned_dense_index<residency_> const& punned,
                                          nvme_load_placement_t const& nvme) noexcept {
    return punned.verbs.load_nvme(punned.index, nvme.path, nvme.key_table_limit, nvme.executor);
}

/** Appends one VRAM shard per USearch device ordinal a VRAM init or load names, on that device's
 *  vendor ordinal; the caller checked every named ordinal against the listing. */
template <vendored_residency_t residency_, typename arguments_type_>
    requires requires(arguments_type_ const& arguments) { arguments.vram; }
inline static util::status_t place_shards(punned_dense_index<residency_> const& punned,
                                          arguments_type_ const& arguments) noexcept {
    usearch_vram_options_t const& vram = arguments.vram;
    punned.verbs.bound_shards(punned.index, arguments.shard_capacity);
    std::span<util::gpu_device_t const> const devices = gpu_devices();
    for (std::int32_t const ordinal : std::span {vram.devices, vram.devices_count})
        if (util::status_t const placed = punned.verbs.emplace(
                punned.index, vram_residency(devices[static_cast<std::size_t>(ordinal)].vendor_ordinal),
                util::no_memory_domain_k);
            failed(placed))
            return placed;
    return util::status_code_t::success_k;
}

/** Creates the index of the variant @p verbs, scoring under @p kernel, and places its shards where
 *  @p options name. The constructors below finish @p outcome only on failure, since a load still
 *  has work to do on success. */
template <vendored_residency_t residency_, typename residency_options_type_>
inline static dense_index_ptr_t make_dense_handle(usearch_dense_metadata_t const& geometry,
                                                  residency_options_type_ const& options,
                                                  dense_verbs<residency_> const& verbs, nk_kernel_kind_t kernel,
                                                  usearch_outcome_t* outcome) noexcept {
    util::connectivity_t const connectivity = geometry.connectivity
                                                  ? static_cast<util::connectivity_t>(geometry.connectivity)
                                                  : util::connectivity_32_k;
    [[maybe_unused]] auto const caller = caller_of<typename dense_verbs<residency_>::executor_t>();
    auto const [created, create_status] = verbs.create(kernel, {geometry.dimensions, connectivity},
                                                       host_allocator_of(options));
    if (failed(create_status)) return propagate_error(create_status, outcome), nullptr;
    dense_index_ptr_t handle = util::allocate_unique<usearch_dense_index_handle_t>(st::default_allocator_t {}, &verbs,
                                                                                   created);
    if (!handle) {
        [[maybe_unused]] util::status_t const destroyed = verbs.destroy(created);
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to allocate the index"), nullptr;
    }
    // Placement is init's job, so a bad domain fails here rather than at the first reservation.
    punned_dense_index<residency_> const punned {verbs, created};
    if (util::status_t const placed = place_shards(punned, options); failed(placed))
        return propagate_error(placed, outcome), nullptr;
    return handle;
}

/** Whether @p residency_ compiled a unit for the CPU class @p cpu_class. */
template <vendored_residency_t residency_>
static constexpr bool cpu_residency_compiled(cpu_class_t cpu_class) noexcept {
    return residency_ == vendored_residency_t::nvme_k ? nvme_class_compiled(cpu_class) : cpu_class_compiled(cpu_class);
}

/** The RAM or NVMe variant of @p dtype on the newest rung of @p ladder that fits under @p ceiling,
 *  the serial floor last. A rung whose table holds no variant of the dtype picks nothing its parent
 *  does not, so the walk goes on. */
template <vendored_residency_t residency_, cpu_class_t... classes_>
inline static dense_verbs<residency_> const* pick_cpu_variant(cpu_ladder<classes_...>, nk_dtype_t dtype,
                                                              cpu_ceiling_t ceiling) noexcept {
    dense_verbs<residency_> const* picked = nullptr;
    auto rung = [&]<cpu_class_t class_>() noexcept {
        if constexpr (cpu_residency_compiled<residency_>(class_))
            if (!picked && cpu_rung_fits(class_, ceiling)) picked = dense_class_tables<residency_, class_>::find(dtype);
    };
    (rung.template operator()<classes_>(), ...);
    return picked;
}

/** The device variant of @p dtype on the newest rung of @p ladder at or under the class of
 *  @p placement whose unit every placed device loads, since only a class's own unit holds
 *  the kernels it dispatches. */
template <vendored_residency_t residency_, gpu_class_t... classes_>
inline static dense_verbs<residency_> const* pick_gpu_variant(gpu_ladder<classes_...>, nk_dtype_t dtype,
                                                              gpu_placement_t const& placement) noexcept {
    dense_verbs<residency_> const* verbs = nullptr;
    auto rung = [&]<gpu_class_t class_>() noexcept {
        if constexpr (dense_class_compiled(class_))
            if (!verbs && class_ <= placement.gpu_class && (placement.loaded & gpu_class_bit(class_)))
                verbs = dense_class_tables<residency_, class_>::find(dtype);
    };
    (rung.template operator()<classes_>(), ...);
    return verbs;
}

/** Picks the RAM variant for one dtype of a RAM init or load, walking the CPU ladder newest-first;
 *  a refused rung falls to the next in the list, so lineages that share a floor interleave. */
template <typename arguments_type_>
    requires requires(arguments_type_ const& arguments) { arguments.ram; }
inline static dense_index_ptr_t make_index(usearch_dense_metadata_t const& geometry, arguments_type_ const& arguments,
                                           nk_dtype_t dtype, nk_kernel_kind_t kernel,
                                           usearch_outcome_t* outcome) noexcept {
    auto const [ceiling, pick_status] = pick_cpu_ceiling(arguments.cpu_class_ceiling);
    if (failed(pick_status)) return propagate_error(pick_status, outcome), nullptr;
    dense_verbs<vendored_residency_t::ram_k> const* const verbs = pick_cpu_variant<vendored_residency_t::ram_k>(
        cpu_ladder_t {}, dtype, ceiling);
    if (!verbs)
        return propagate_error(usearch_status_unsupported_k, outcome, "No compiled variant serves the geometry"),
               nullptr;
    return make_dense_handle(geometry, arguments, *verbs, kernel, outcome);
}

/** Picks the NVMe variant for one dtype on the RAM ladder's classes that compiled one, for a view
 *  or a loaded index alike. The parts' headers name the metric @p kernel was read from, so the
 *  index checks them against each other rather than against it. */
template <typename nvme_placement_type_>
    requires std::is_same_v<nvme_placement_type_, nvme_placement_t> ||
             std::is_same_v<nvme_placement_type_, nvme_load_placement_t>
inline static dense_index_ptr_t make_index(usearch_dense_metadata_t const& geometry, nvme_placement_type_ const& nvme,
                                           nk_dtype_t dtype, nk_kernel_kind_t kernel,
                                           usearch_outcome_t* outcome) noexcept {
    auto const [ceiling, pick_status] = pick_cpu_ceiling(nvme.cpu_class_ceiling);
    if (failed(pick_status)) return propagate_error(pick_status, outcome), nullptr;
    dense_verbs<vendored_residency_t::nvme_k> const* const verbs = pick_cpu_variant<vendored_residency_t::nvme_k>(
        cpu_ladder_t {}, dtype, ceiling);
    if (!verbs)
        return propagate_error(usearch_status_unsupported_k, outcome, "No compiled variant serves the geometry"),
               nullptr;
    return make_dense_handle(geometry, nvme, *verbs, kernel, outcome);
}

/** The VRAM sibling of the RAM @ref make_index: the best class every device loads, narrowed to
 *  the GPU class ceiling when one is named, tops the vendor's ladder, whose first rung the
 *  devices run with a variant of the dtype serves; every dtype has a kit there, and
 *  @ref with_variant admits only the metrics its family scores by. */
template <typename arguments_type_>
    requires requires(arguments_type_ const& arguments) { arguments.vram; }
inline static dense_index_ptr_t make_index(usearch_dense_metadata_t const& geometry, arguments_type_ const& arguments,
                                           nk_dtype_t dtype, nk_kernel_kind_t kernel,
                                           usearch_outcome_t* outcome) noexcept {
    auto const [placement, status] = resolve_placement(arguments.vram, arguments.gpu_class_ceiling);
    if (failed(status)) return propagate_error(status, outcome), nullptr;
    // Each ladder's rungs serve only their own vendor's devices, so at most one ladder answers.
    if (dense_verbs<vendored_residency_t::vram_nvidia_k> const* const verbs =
            pick_gpu_variant<vendored_residency_t::vram_nvidia_k>(nvidia_ladder_t {}, dtype, placement))
        return make_dense_handle(geometry, arguments, *verbs, kernel, outcome);
    if (dense_verbs<vendored_residency_t::vram_amd_k> const* const verbs =
            pick_gpu_variant<vendored_residency_t::vram_amd_k>(amd_ladder_t {}, dtype, placement))
        return make_dense_handle(geometry, arguments, *verbs, kernel, outcome);
    if (dense_verbs<vendored_residency_t::vram_apple_k> const* const verbs =
            pick_gpu_variant<vendored_residency_t::vram_apple_k>(apple_ladder_t {}, dtype, placement))
        return make_dense_handle(geometry, arguments, *verbs, kernel, outcome);
    return propagate_error(usearch_status_unsupported_k, outcome, "This build carries no kernels for the devices"),
           nullptr;
}

#pragma endregion Construction

/** What @c usearch_dense_cursor_t owns: the walk state of one variant, counted as a child of its
 *  index, and the table whose entries step and free it, which outlives every index. */
struct usearch_dense_cursor_handle_t {
    dense_variant_tables_t tables;
    void* walk = nullptr;

    /** The handle the cursor was opened on, only ever compared with the one each pull passes. */
    usearch_dense_index_handle_t const* opened_on = nullptr;

    /** Set while a pull runs, so an overlapping one is refused rather than racing it. */
    util::u32_t busy = 0;

    /** The executor calls naming the cursor, which its free waits out. */
    fu::lifetime_t lifetime;

    usearch_dense_cursor_handle_t(dense_variant_tables_t picked, usearch_dense_index_handle_t const* index) noexcept
        : tables(picked), opened_on(index) {}
    usearch_dense_cursor_handle_t(usearch_dense_cursor_handle_t const&) = delete;
    usearch_dense_cursor_handle_t& operator=(usearch_dense_cursor_handle_t const&) = delete;
    ~usearch_dense_cursor_handle_t() noexcept {
        if (walk) visit_tables([&](auto const* verbs) noexcept { verbs->cursor_free(walk); }, tables);
    }
};

struct usearch_dense_refine_plan_handle_t {
    held_plan<plan_operation_t::refine_k, usearch_dense_index_handle_t, dense_variant_tables_t> held;
};

struct usearch_dense_reshard_plan_handle_t {
    held_plan<plan_operation_t::reshard_k, usearch_dense_index_handle_t, dense_variant_tables_t> held;
};

inline static char const* dense_metric_name(usearch_dense_metric_t metric) noexcept {
    switch (metric) {
    case usearch_dense_metric_inner_k: return "inner";
    case usearch_dense_metric_angular_k: return "angular";
    case usearch_dense_metric_euclidean_k: return "euclidean";
    case usearch_dense_metric_hamming_k: return "hamming";
    case usearch_dense_metric_jaccard_k: return "jaccard";
    case usearch_dense_metric_unknown_k: return "unknown";
    default: return "unrecognized";
    }
}

inline static usearch_status_t dense_metric_from_name(usearch_bytes_view_t name,
                                                      usearch_dense_metric_t* metric) noexcept {
    std::string_view const spelled = as_text(name);
    if (spelled == "unknown") return *metric = usearch_dense_metric_unknown_k, usearch_status_success_k;
    for (int code = usearch_dense_metric_inner_k; code <= usearch_dense_metric_jaccard_k; ++code)
        if (spelled == dense_metric_name(static_cast<usearch_dense_metric_t>(code)))
            return *metric = static_cast<usearch_dense_metric_t>(code), usearch_status_success_k;
    return usearch_status_invalid_argument_k;
}

#pragma region Lifetime

/** Refuses at init, before any variant is picked or device touched, a geometry the engines would
 *  only refuse at the first growth: no dimensions, sub-byte rows ending inside a storage value, or
 *  a connectivity that is not a power of two within @c connectivity_t; zero derives the default. */
inline static bool refuses_geometry(usearch_dense_metadata_t const& geometry, usearch_outcome_t* outcome) noexcept {
    nk_dtype_t const dtype = nk_dtype_of(geometry.quantization);
    std::size_t const connectivity = geometry.connectivity;
    // A dtype the build leaves out is refused by `with_variant`, so its packing is never read here.
    bool const stored = dense_dtypes_t::index_of(dtype) != dense_dtypes_t::size_k;
    bool const filled = !stored || geometry.dimensions % nk_dimensions_per_value(dtype) == 0;
    bool const shaped = !connectivity || (std::has_single_bit(connectivity) &&
                                          connectivity == static_cast<util::connectivity_t>(connectivity));
    if (geometry.dimensions && filled && shaped) return false;
    return !propagate_error(usearch_status_config_mismatch_k, outcome,
                            "The dimensions or connectivity cannot shape a graph");
}

/** Routes the geometry onto its variant, built where @p options name: every numeric dtype speaks
 *  inner, angular & euclidean; the bit dtype speaks inner, hamming & jaccard. A storage dtype the
 *  build's @c USEARCH_DENSE_DTYPES left out is unsupported rather than unknown. */
template <typename residency_options_type_>
inline static dense_index_ptr_t with_variant(usearch_dense_metadata_t const& geometry,
                                             residency_options_type_ const& options,
                                             usearch_outcome_t* outcome) noexcept {
    nk_dtype_t const dtype = nk_dtype_of(geometry.quantization);
    if (dense_dtypes_t::index_of(dtype) == dense_dtypes_t::size_k) {
        // Only f32, f64 & the geospatial i32 cross the boundary without ever being stored as rows,
        // so any other dtype the table knows was left out.
        if (dtype == nk_dtype_unknown_k || dtype == nk_f32_k || dtype == nk_f64_k || dtype == nk_i32_k)
            return propagate_error(usearch_status_unknown_kind_k, outcome, "Unsupported quantization"), nullptr;
        return propagate_error(usearch_status_unsupported_k, outcome,
                               "This build's USEARCH_DENSE_DTYPES leaves the quantization out"),
               nullptr;
    }
    bool const bits = dtype == nk_u1_k;
    switch (geometry.metric) {
    case usearch_dense_metric_inner_k: return make_index(geometry, options, dtype, nk_kernel_dot_k, outcome);
    case usearch_dense_metric_angular_k:
        if (!bits) return make_index(geometry, options, dtype, nk_kernel_angular_k, outcome);
        break;
    case usearch_dense_metric_euclidean_k:
        if (!bits) return make_index(geometry, options, dtype, nk_kernel_euclidean_k, outcome);
        break;
    case usearch_dense_metric_hamming_k:
        if (bits) return make_index(geometry, options, dtype, nk_kernel_hamming_k, outcome);
        return propagate_error(usearch_status_unknown_kind_k, outcome, "This metric needs a bit-packed quantization"),
               nullptr;
    case usearch_dense_metric_jaccard_k:
        if (bits) return make_index(geometry, options, dtype, nk_kernel_jaccard_k, outcome);
        return propagate_error(usearch_status_unknown_kind_k, outcome, "This metric needs a bit-packed quantization"),
               nullptr;
    default: break;
    }
    return propagate_error(usearch_status_unknown_kind_k, outcome,
                           "No kernel kit is wired for this (quantization,metric) pair"),
           nullptr;
}

inline static prepared_call_t serve_dense_init_ram(usearch_dense_init_ram_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    *arguments.index = nullptr;
    if (util::past_last_enumerator(arguments.metric, usearch_dense_metric_jaccard_k))
        return propagate_error(usearch_status_invalid_argument_k, outcome, "Unknown metric"), prepared;
    usearch_dense_metadata_t const geometry {arguments.metric, arguments.quantization, arguments.dimensions,
                                             arguments.connectivity};
    if (refuses_geometry(geometry, outcome)) return prepared;
    dense_index_ptr_t index = with_variant(geometry, arguments, outcome);
    if (!index) return prepared;
    *arguments.index = index.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_dense_init_vram(usearch_dense_init_vram_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    *arguments.index = nullptr;
    if (util::past_last_enumerator(arguments.metric, usearch_dense_metric_jaccard_k))
        return propagate_error(usearch_status_invalid_argument_k, outcome, "Unknown metric"), prepared;
    usearch_dense_metadata_t const geometry {arguments.metric, arguments.quantization, arguments.dimensions,
                                             arguments.connectivity};
    if (refuses_geometry(geometry, outcome)) return prepared;
    dense_index_ptr_t index = with_variant(geometry, arguments, outcome);
    if (!index) return prepared;
    *arguments.index = index.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

/** Fills every field a checkpoint holds; the type holds nothing a checkpoint cannot say. */
inline static void adopt_metadata(util::safegraphs_metadata_t const& source,
                                  usearch_dense_metadata_t* metadata) noexcept {
    metadata->dimensions = regular_width(source.value_shape).value_or(0);
    metadata->connectivity = source.connectivity;
    metadata->quantization = usearch_dtype_of(dense::nk_dtype_of(source.value_dtype));
    std::string_view const metric = source.metric.view();
    metadata->metric = usearch_metric_of(nk_kernel_named(metric.data(), metric.size()));
}

/** Builds a handle from the geometry @p source holds, but for a non-zero @p connectivity, placed
 *  where @p options name, and copies @p source into it; a failed or cancelled load frees the handle
 *  and leaves @c *index null. */
template <typename source_type_, typename residency_options_type_>
inline static void load_dense_index(source_type_ source, residency_options_type_ const& options,
                                    std::size_t connectivity, usearch_executor_t executor, usearch_progress_t progress,
                                    usearch_dense_index_t* index, usearch_outcome_t* outcome) noexcept {
    constexpr bool from_path_k = std::is_same_v<source_type_, std::string_view>;
    bool const empty = [&]() noexcept {
        if constexpr (from_path_k) return source.empty();
        else return source.bytes.empty();
    }();
    if (empty)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The checkpoint must not be empty"), void();
    auto const [checkpoint, read_status] = [&]() noexcept {
        if constexpr (from_path_k) return util::safegraphs_read_metadata(source);
        else return safegraphs_read_metadata(source, copy_off_device);
    }();
    if (failed(read_status)) return propagate_error(read_status, outcome), void();
    usearch_dense_metadata_t geometry {};
    adopt_metadata(checkpoint, &geometry);
    // A narrower connectivity reaches the shards too, whose load refuses it.
    if (connectivity) geometry.connectivity = connectivity;
    // More parts than named devices keep a shard each, part `p` on device `p` modulo their count.
    residency_options_type_ placed = options;
    util::growing_buffer<int32_t> part_devices {util::global_allocator};
    if constexpr (std::is_same_v<residency_options_type_, usearch_dense_load_vram_t> ||
                  std::is_same_v<residency_options_type_, usearch_dense_load_vram_buffer_t>)
        if (options.vram.devices && options.vram.devices_count && checkpoint.parts > options.vram.devices_count) {
            if (failed(part_devices.resize(checkpoint.parts)))
                return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to list the parts' devices"),
                       void();
            for (std::size_t part = 0; part != part_devices.size(); ++part)
                part_devices[part] = options.vram.devices[part % options.vram.devices_count];
            placed.vram.devices = part_devices.data();
            placed.vram.devices_count = checkpoint.parts;
        }
    dense_index_ptr_t loaded = with_variant(geometry, placed, outcome);
    if (!loaded) return;
    bool filled = false;
    visit_punned(*loaded, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
        typename punned_dense_index<residency_>::executor_t call_executor;
        typename punned_dense_index<residency_>::executor_t* const typed = executor_of(punned, executor, call_executor,
                                                                                       outcome);
        if (!typed) return;
        progress_ticks_t ticks {progress, 0};
        util::status_t const status = [&]() noexcept {
            if constexpr (std::is_same_v<source_type_, std::string_view>)
                return punned.verbs.load(punned.index, source, *typed, ticks);
            else return punned.verbs.load_buffer(punned.index, source, *typed, ticks);
        }();
        filled = succeeded(status) || propagate_error(status, outcome);
    });
    if (!filled) return;
    *index = loaded.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
}

inline static prepared_call_t serve_dense_load_ram(usearch_dense_load_ram_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    load_dense_index(as_text(arguments.path), arguments, arguments.connectivity, arguments.executor, arguments.progress,
                     arguments.index, outcome);
    return prepared;
}

inline static prepared_call_t serve_dense_load_vram(usearch_dense_load_vram_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    load_dense_index(as_text(arguments.path), arguments, arguments.connectivity, arguments.executor, arguments.progress,
                     arguments.index, outcome);
    return prepared;
}

inline static prepared_call_t serve_dense_load_ram_buffer(usearch_dense_load_ram_buffer_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    load_dense_index(util::checkpoint_source_t {as_bytes(arguments.buffer)}, arguments, arguments.connectivity,
                     arguments.executor, arguments.progress, arguments.index, outcome);
    return prepared;
}

inline static prepared_call_t serve_dense_load_vram_buffer(usearch_dense_load_vram_buffer_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    // A VRAM `usearch_dense_save_buffer` leaves its checkpoint on the device, where it is read.
    load_dense_index(checkpoint_source_of(as_bytes(arguments.buffer)), arguments, arguments.connectivity,
                     arguments.executor, arguments.progress, arguments.index, outcome);
    return prepared;
}

inline static prepared_call_t serve_dense_view_ram(usearch_dense_view_ram_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    *arguments.index = nullptr;
    propagate_error(usearch_status_unsupported_k, outcome,
                    "RAM shards copy a checkpoint in and cannot serve a mapping in place yet");
    return prepared;
}

inline static prepared_call_t serve_dense_view_nvme(usearch_dense_view_nvme_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    usearch_nvme_options_t const& nvme = arguments.nvme;
    nvme_executor_t* const executor = arguments.executor ? residency_executor<nvme_executor_t>(*arguments.executor)
                                                         : nullptr;
    if (arguments.executor && !executor)
        return propagate_error(usearch_status_device_k, outcome,
                               "The executor's kind must match the handle's residency"),
               prepared;
    if (!arguments.path.data || !arguments.path.length || (nvme.paths_count && !nvme.paths))
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The paths must name storage"), prepared;

    std::size_t const paths_count = nvme.paths ? nvme.paths_count : 0;
    util::growing_buffer<std::string_view> paths {util::global_allocator};
    if (failed(paths.resize(paths_count)))
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to list the paths"), prepared;
    for (std::size_t path = 0; path != paths_count; ++path) paths[path] = as_text(nvme.paths[path]);

    // The view's own header read, so a transport ID names a checkpoint as a file path does.
    auto const [checkpoint, read_status] = util::nvme_read_metadata<fu::standard_yield_t>(as_text(arguments.path));
    if (failed(read_status)) return propagate_error(read_status, outcome), prepared;
    usearch_dense_metadata_t geometry {};
    adopt_metadata(checkpoint, &geometry);
    nvme_placement_t const placement {as_text(arguments.path), to_span(paths), arguments.cpu_class_ceiling,
                                      arguments.key_table_limit, executor};
    dense_index_ptr_t index = with_variant(geometry, placement, outcome);
    if (!index) return prepared;
    *arguments.index = index.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_dense_load_nvme(usearch_dense_load_nvme_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    nvme_executor_t* const executor = arguments.executor ? residency_executor<nvme_executor_t>(*arguments.executor)
                                                         : nullptr;
    if (arguments.executor && !executor)
        return propagate_error(usearch_status_device_k, outcome,
                               "The executor's kind must match the handle's residency"),
               prepared;
    if (!arguments.path.data || !arguments.path.length)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The path must name a manifest"), prepared;
    if (arguments.nvme.paths_count)
        return propagate_error(usearch_status_unsupported_k, outcome,
                               "A loaded index serves its parts where the manifest it rewrites points"),
               prepared;
    std::string_view const path = as_text(arguments.path);
    auto const [checkpoint, read_status] = util::nvme_read_metadata<fu::standard_yield_t>(path);
    if (failed(read_status)) return propagate_error(read_status, outcome), prepared;
    usearch_dense_metadata_t geometry {};
    adopt_metadata(checkpoint, &geometry);
    nvme_load_placement_t const placement {path, arguments.cpu_class_ceiling, arguments.key_table_limit, executor};
    dense_index_ptr_t index = with_variant(geometry, placement, outcome);
    if (!index) return prepared;
    *arguments.index = index.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_dense_reserve(usearch_dense_reserve_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (rejects_index(arguments.index, outcome)) return prepared;
    usearch_dense_index_handle_t const& handle = *arguments.index;
    visit_tables(
        [&](auto const* verbs) noexcept { propagate_error(verbs->reserve(handle.index, arguments.capacity), outcome); },
        handle.tables);
    return prepared;
}

inline static prepared_call_t serve_dense_clear(usearch_dense_clear_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (rejects_index(arguments.index, outcome)) return prepared;
    usearch_dense_index_handle_t const& handle = *arguments.index;
    visit_tables([&](auto const* verbs) noexcept { propagate_error(verbs->clear(handle.index), outcome); },
                 handle.tables);
    return prepared;
}

#pragma endregion Lifetime

#pragma region Insertion and Search

/** Applies @p visitor to the variant @p handle picked, as
 *  <tt>visitor(punned_dense_index<residency>)</tt>. */
template <typename visitor_type_>
inline static void visit_punned(usearch_dense_index_handle_t const& handle, visitor_type_&& visitor) noexcept {
    visit_tables(
        [&]<vendored_residency_t residency_>(dense_verbs<residency_> const* verbs) noexcept {
            visitor(punned_dense_index<residency_> {*verbs, handle.index});
        },
        handle.tables);
}

/** NumKong's dtype of rows in @p dtype, @p columns wide, or unknown once @p outcome refuses one
 *  NumKong lacks or sub-byte rows ending inside a byte, which its casts and indexes cannot hold. */
inline static nk_dtype_t rows_dtype_of(usearch_dtype_t const& dtype, std::size_t columns,
                                       usearch_outcome_t* outcome) noexcept {
    nk_dtype_t const rows_dtype = nk_dtype_of(dtype);
    if (rows_dtype == nk_dtype_unknown_k) propagate_error(usearch_status_unknown_kind_k, outcome, "Unknown dtype");
    else if (columns % nk_dimensions_per_value(rows_dtype))
        return propagate_error(usearch_status_shape_mismatch_k, outcome, "Sub-byte rows come in whole bytes"),
               nk_dtype_unknown_k;
    return rows_dtype;
}

/** Refuses @p count rows of @p columns values unless that is the dimensions @p index was built
 *  with. */
inline static bool rejects_columns(usearch_dense_index_handle_t const& index, std::size_t count, std::size_t columns,
                                   usearch_outcome_t* outcome) noexcept {
    std::size_t dimensions = 0;
    std::visit([&](auto const* verbs) noexcept { dimensions = verbs->geometry(index.index).dimensions; }, index.tables);
    return count && columns != dimensions &&
           !propagate_error(usearch_status_shape_mismatch_k, outcome, "The rows' width differs from the index's");
}

/** @p count rows of the C view @p rows as the engines take them, their dtype riding along. */
inline static us::dense::rows_view_t rows_of(usearch_rows_view_t const& rows, std::size_t count) noexcept {
    return {static_cast<util::byte_t const*>(rows.data), count, rows.columns, rows.stride, nk_dtype_of(rows.dtype)};
}

inline static prepared_call_t serve_dense_insert(usearch_dense_insert_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    usearch_traversal_stats_t* const stats = arguments.stats;
    usearch_keys_view_t const keys = arguments.keys;
    usearch_rows_view_t const vectors = arguments.vectors;
    std::size_t const count = arguments.count;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (!count) return propagate_error(usearch_status_success_k, outcome, nullptr), prepared;
    if (!keys.data || !vectors.data)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "Keys and vectors must not be null"),
               prepared;
    if (keys.stride && keys.stride < sizeof(usearch_key_t))
        return propagate_error(usearch_status_unsupported_layout_k, outcome, "The key stride is shorter than a key"),
               prepared;
    if (rejects_expansion_factor(arguments.expansion_factor, outcome) ||
        rejects_columns(*arguments.index, count, vectors.columns, outcome))
        return prepared;
    visit_punned(*arguments.index, [&]<vendored_residency_t residency_>(
                                       punned_dense_index<residency_> punned) noexcept {
        nk_dtype_t const source_dtype = rows_dtype_of(vectors.dtype, vectors.columns, outcome);
        if (source_dtype == nk_dtype_unknown_k) return;
        typename punned_dense_index<residency_>::executor_t call_executor;
        typename punned_dense_index<residency_>::executor_t* const executor = executor_of(punned, arguments.executor,
                                                                                          call_executor, outcome);
        if (!executor) return;
        using key_t = typename dense_verbs<residency_>::key_t;
        static_assert(sizeof(key_t) == sizeof(usearch_key_t), "The engine reads the caller's keys in place");
        if (vectors.stride && vectors.stride < us::dense::packed_bytes(source_dtype, vectors.columns))
            return propagate_error(usearch_status_unsupported_layout_k, outcome, "The stride is shorter than one row"),
                   void();
        nk::vector_view<key_t> const uuids {reinterpret_cast<nk::byte_t const*>(keys.data), count, keys.stride};
        progress_ticks_t ticks {arguments.progress, count};
        insert_config_t const config {static_cast<candidates_count_t>(arguments.expansion_factor)};
        if (crossed(punned.verbs.insert(punned.index, uuids, rows_of(vectors, count), config, *executor, ticks), stats,
                    outcome))
            propagate_error(usearch_status_success_k, outcome, nullptr);
    });
    return prepared;
}

inline static prepared_call_t serve_dense_refine(usearch_dense_refine_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (!accepts_plan(arguments, outcome) || rejects_expansion_factor(arguments.refine.expansion_factor, outcome))
        return prepared;
    visit_punned(*arguments.index,
                 [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
                     typename punned_dense_index<residency_>::executor_t call_executor;
                     typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                         punned, arguments.executor, call_executor, outcome);
                     if (!executor) return;
                     progress_ticks_t ticks {arguments.progress, punned.verbs.size(punned.index)};
                     refine_config_t const config = refine_config_of(arguments.refine);
                     auto const open_plan = [&]() noexcept {
                         return punned.verbs.refine_plan_open(punned.index, config, *executor);
                     };
                     publish_refined(arguments,
                                     drive_planned(arguments, arguments.plan, punned.verbs.refine_plan,
                                                   arguments.index->tables, *executor, ticks, open_plan),
                                     outcome);
                 });
    return prepared;
}

inline static prepared_call_t serve_dense_health(usearch_dense_health_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (rejects_index(arguments.index, outcome)) return prepared;
    visit_punned(*arguments.index,
                 [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
                     typename punned_dense_index<residency_>::executor_t call_executor;
                     typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                         punned, arguments.executor, call_executor, outcome);
                     if (!executor) return;
                     auto const [audit, status] = punned.verbs.health(punned.index, *executor);
                     if (failed(status)) return propagate_error(status, outcome), void();
                     *arguments.reachability = reachability_of(audit);
                     propagate_error(usearch_status_success_k, outcome, nullptr);
                 });
    return prepared;
}

/** Whether @p rows name storage of a dtype the engines cast, each row in whole bytes and at least
 *  one packed row apart; false once @p outcome records why not. */
inline static bool accepts_rows(usearch_rows_view_t const& rows, usearch_outcome_t* outcome) noexcept {
    if (!rows.data) return propagate_error(usearch_status_invalid_argument_k, outcome, "The rows must name storage");
    nk_dtype_t const source_dtype = rows_dtype_of(rows.dtype, rows.columns, outcome);
    if (source_dtype == nk_dtype_unknown_k) return false;
    if (rows.stride && rows.stride < us::dense::packed_bytes(source_dtype, rows.columns))
        return propagate_error(usearch_status_unsupported_layout_k, outcome, "The stride is shorter than one row");
    return true;
}

/**
 *  @brief The one loop every row verb drives on a variant that serves it: hands @p rows to @p sink
 *      chunk by chunk, each variant importing its rows into its own dtype.
 *
 *  Chunks hold whole queries of @p rows_per_query rows, one per step of @p progress, or the whole
 *  call without a handler, as each engine bounds its own scratch; progress counts queries. Each
 *  chunk is one call of the verb, so the variant rewinds its arenas once per chunk. Finishes
 *  @p outcome only on failure, leaving the success to the verb once its last output is written.
 */
template <vendored_residency_t residency_, typename sink_type_>
inline static bool for_each_dense_chunk(punned_dense_index<residency_> punned, usearch_executor_t executor_handle, //
                                        std::size_t rows_count, usearch_rows_view_t const& rows,                   //
                                        std::size_t rows_per_query, search_config_t config,                        //
                                        usearch_progress_t progress,                                               //
                                        usearch_traversal_stats_t* stats, usearch_outcome_t* outcome,              //
                                        sink_type_&& sink) noexcept {
    if (stats) *stats = {};
    if (!rows_count) return true;
    if (!accepts_rows(rows, outcome)) return false;
    typename punned_dense_index<residency_>::executor_t call_executor;
    typename punned_dense_index<residency_>::executor_t* const executor = executor_of(punned, executor_handle,
                                                                                      call_executor, outcome);
    if (!executor) return false;

    std::size_t const queries = rows_count / rows_per_query;
    progress_ticks_t ticks {progress, queries};
    std::size_t const chunk = rows_per_query * ticks.slice();
    us::dense::rows_view_t const all = rows_of(rows, rows_count);
    for (std::size_t resolved = 0; resolved != rows_count;) {
        std::size_t const taking = util::min_of(chunk, rows_count - resolved);
        if (!crossed(sink(all.slice(resolved, taking), *executor, config, resolved, taking), stats, outcome))
            return false;
        resolved += taking;
        if (ticks(resolved / rows_per_query, queries) == util::continuation_t::cancel_k)
            return propagate_error(usearch_status_cancelled_k, outcome, "The handler stopped the call");
    }
    return true;
}

/** The matching verbs' sink on one serving variant: keys and scores go to @p outputs as the walk
 *  writes them, viewed as one row of @c wanted per output row; @p rows_per_query input rows share
 *  one output row, and @p count output rows land, each chunk taking its rows of @p hints. */
template <vendored_residency_t residency_, typename verb_type_>
inline static bool match_dense_rows(punned_dense_index<residency_> punned, usearch_executor_t executor, //
                                    std::size_t count, usearch_rows_view_t const& rows,                 //
                                    std::size_t rows_per_query, ranked_hints_view_t hints,              //
                                    matches_outputs_t const& outputs,                                   //
                                    search_config_t config, usearch_progress_t progress,                //
                                    usearch_traversal_stats_t* stats, usearch_outcome_t* outcome,       //
                                    verb_type_&& verb) noexcept {
    using key_t = typename dense_verbs<residency_>::key_t;
    static_assert(sizeof(key_t) == sizeof(usearch_key_t), "Keys land in the arena as the walk writes them");
    std::size_t const wanted = outputs.wanted;
    nk::matrix_span<key_t> const keys {reinterpret_cast<key_t*>(outputs.keys), count, wanted};
    nk::matrix_span<util::f64_t> const scores {outputs.scores, count, wanted};
    auto sink = [&](us::dense::rows_view_t chunk_rows, typename punned_dense_index<residency_>::executor_t& executor,
                    search_config_t chunk_config, std::size_t resolved, std::size_t taking) noexcept {
        std::size_t const first = resolved / rows_per_query, matched = taking / rows_per_query;
        nk::range_t const chunk_range = nk::range(first, first + matched);
        ranked_matches_span_t const matches {keys[chunk_range, nk::slice], scores[chunk_range, nk::slice],
                                             std::span<std::size_t> {outputs.counts + first, matched}};
        ranked_hints_view_t const chunk_hints = hints.counts.empty()
                                                    ? ranked_hints_view_t {}
                                                    : ranked_hints_view_t {hints.keys[chunk_range, nk::slice],
                                                                           hints.counts.subspan(first, matched)};
        return verb(chunk_rows, chunk_hints, matches, chunk_config, executor);
    };
    return for_each_dense_chunk(punned, executor, count * rows_per_query, rows, rows_per_query, config, progress, stats,
                                outcome, sink);
}

/** Submits the search @p arguments name into @p outputs, their transfer to @p published behind it,
 *  and leaves the call to the stream that runs both last, when that stream may finish it: an
 *  executor's NVIDIA or AMD index on one device, outputs in device memory there, no stats, hints,
 *  predicate or progress handler, queries in one window in a dtype the device casts, and on AMD a
 *  walk. Every condition is decided before anything is submitted: false, submitting nothing, for
 *  every other call, which searches and waits, and a search once submitted never runs again. */
template <vendored_residency_t residency_>
inline static bool hands_search_to_stream(punned_dense_index<residency_> punned,
                                          usearch_dense_search_t const& arguments, usearch_arena_handle_t& arena,
                                          matches_outputs_t const& outputs, matches_outputs_t const& published,
                                          ranked_hints_view_t hints, prepared_call_t& prepared) noexcept {
    if (!arguments.executor || !arena.device_memory || arguments.stats || arguments.progress.callback ||
        arguments.predicate.callback || !hints.counts.empty())
        return false;
    using executor_t = typename punned_dense_index<residency_>::executor_t;
    executor_t* const executor = residency_executor<executor_t>(*arguments.executor);
    if (!executor) return false;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!accepts_rows(arguments.queries, outcome)) return true;
    std::size_t const count = arguments.count, wanted = outputs.wanted;
    nk::matrix_span<util::uuid128_t> const keys {reinterpret_cast<util::uuid128_t*>(outputs.keys), count, wanted};
    nk::matrix_span<util::f64_t> const scores {outputs.scores, count, wanted};
    ranked_matches_span_t const matches {keys, scores, std::span<std::size_t> {outputs.counts, count}};
    auto [submitted, status] = punned.verbs.submit_search(
        punned.index, rows_of(arguments.queries, count), matches,
        search_config_of(arguments.expansion_factor, arguments.traversal), *executor);
    if (status == util::status_code_t::unsupported_k) return false;
    if (failed(status)) return propagate_error(status, outcome), true;
    // The shards share the arena's device, so the transfers ride the stream that finishes the call
    if (util::status_t const queued = transfer_matches(arena, published, outputs, count); failed(queued))
        return propagate_error(drained(arena, queued), outcome), true;
    holding_call_t& holding = arguments.executor->holding_call;
    holding.device_claim = std::move(submitted.claim);
    holding.watch = submitted.watch;
    *arguments.matches = published.view();
    prepared = {{usearch_status_success_k, nullptr}, submitted.lead};
    return true;
}

/** The C hints @p given of @p count queries into @p hints, none when @p given is @c NULL; false
 *  once @p outcome records why they do not parse. */
inline static bool hints_of_view(usearch_matches_view_t const* given, std::size_t count, arena_residency_t residency,
                                 ranked_hints_view_t& hints, usearch_outcome_t* outcome) noexcept {
    if (rejects_hints(given, count, residency, outcome)) return false;
    if (given && count)
        hints = {{reinterpret_cast<util::uuid128_t const*>(given->keys), count, given->columns},
                 {given->counts, count}};
    return true;
}

inline static prepared_call_t serve_dense_search(usearch_dense_search_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    std::size_t const count = arguments.count, wanted = arguments.wanted;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (rejects_expansion_factor(arguments.expansion_factor, outcome, arguments.traversal) ||
        rejects_columns(*arguments.index, count, arguments.queries.columns, outcome))
        return prepared;
    predicate_t const predicate = predicate_of(arguments.predicate);
    visit_punned(
        *arguments.index, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
            arena_residency_t const residency = punned.verbs.residency(punned.index, 0);
            ranked_hints_view_t hints;
            if (!hints_of_view(arguments.hints, count, residency, hints, outcome) ||
                !accepts_traversal(residency, arguments.traversal, arguments.predicate, outcome))
                return;
            usearch_arena_handle_t* const arena = rewind_arena(arguments.arena, arguments.executor, residency,
                                                               {arguments.queries.data}, outcome);
            if (!arena) return;
            if (!count) return propagate_error(usearch_status_success_k, outcome, nullptr), void();
            if (!wanted || !punned.verbs.size(punned.index)) {
                // No walk serves zero matches or an empty index, whose shards may not have grown
                // on any device yet; the counts are zeros staged on the host.
                auto const [zeros, carve_status] = carve_matches(host_pages_t {*arena}, count, 0);
                if (failed(carve_status)) return propagate_error(carve_status, outcome), void();
                for (std::size_t query = 0; query != count; ++query) zeros.counts[query] = 0;
                auto const [matches, publish_status] = publish_matches(*arena, zeros, count);
                if (failed(publish_status)) return propagate_error(publish_status, outcome), void();
                *arguments.matches = matches;
                return propagate_error(usearch_status_success_k, outcome, nullptr), void();
            }
            // A device's matches are carved on it, where the shards' rankings merge in place, and
            // page-locked room before anything is submitted, as pinning waits on the device.
            auto [outputs, carve_status] = arena->device_memory ? carve_matches(arena->device_memory, count, wanted)
                                                                : carve_matches(arena->memory, count, wanted);
            if (failed(carve_status)) return propagate_error(carve_status, outcome), void();
            auto const [published, published_status] = carve_published_matches(*arena, outputs, count);
            if (failed(published_status)) return propagate_error(published_status, outcome), void();
            if (hands_search_to_stream(punned, arguments, *arena, outputs, published, hints, prepared)) return;
            bool const searched = match_dense_rows(
                punned, arguments.executor, count, arguments.queries, 1, hints, outputs,
                search_config_of(arguments.expansion_factor, arguments.traversal), arguments.progress, arguments.stats,
                outcome,
                [&](auto rows, ranked_hints_view_t chunk_hints, ranked_matches_span_t matches, search_config_t config,
                    auto& executor) noexcept {
                    return punned.verbs.search(punned.index, rows, chunk_hints, matches, config, predicate, executor);
                });
            if (!searched) return;
            if (published.counts != outputs.counts)
                if (util::status_t const copied = drained(*arena, transfer_matches(*arena, published, outputs, count));
                    failed(copied))
                    return propagate_error(copied, outcome), void();
            *arguments.matches = published.view();
            propagate_error(usearch_status_success_k, outcome, nullptr);
        });
    return prepared;
}

inline static prepared_call_t serve_dense_count(usearch_dense_count_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    util::uuid128_t const key = uuid_of(arguments.key);
    if (rejects_index(arguments.index, outcome)) return prepared;
    visit_punned(
        *arguments.index, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
            typename punned_dense_index<residency_>::executor_t call_executor;
            typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                punned, arguments.executor, call_executor, outcome);
            if (!executor) return;
            // The single key rides the batched lookup, which an NVMe view answers with one scan of
            // its key columns.
            propagate_error(punned.verbs.count(punned.index, {&key, 1}, {arguments.entries, 1}, *executor), outcome);
        });
    return prepared;
}

inline static prepared_call_t serve_dense_get(usearch_dense_get_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    util::uuid128_t const key = uuid_of(arguments.key);
    usearch_dtype_t const& outputs_dtype = arguments.outputs_dtype;
    if (rejects_index(arguments.index, outcome)) return prepared;
    visit_punned(
        *arguments.index, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
            std::size_t const dimensions = punned.verbs.geometry(punned.index).dimensions;
            nk_dtype_t const target_dtype = rows_dtype_of(outputs_dtype, dimensions, outcome);
            if (target_dtype == nk_dtype_unknown_k) return;
            usearch_arena_handle_t* const arena = rewind_arena(arguments.arena, arguments.executor,
                                                               punned.verbs.residency(punned.index, 0), {}, outcome);
            if (!arena) return;
            typename punned_dense_index<residency_>::executor_t call_executor;
            typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                punned, arguments.executor, call_executor, outcome);
            if (!executor) return;
            // The single key rides the batched lookups: they size the outputs, then fill them.
            std::size_t entries = 0;
            if (util::status_t const counted = punned.verbs.count(punned.index, {&key, 1}, {&entries, 1}, *executor);
                failed(counted))
                return propagate_error(counted, outcome), void();
            if (!entries) return propagate_error(usearch_status_success_k, outcome, nullptr), void();
            std::size_t const row_bytes = us::dense::packed_bytes(target_dtype, dimensions);
            // Every residency casts into the rows itself, a device gathering into its arena, or
            // copying to the arena's page-locked memory behind its gather.
            if (util::wraps_on_multiply(entries, row_bytes))
                return propagate_error(usearch_status_overflow_k, outcome, "The entries overflow the address space"),
                       void();
            std::byte* const rows = arena->device_memory ? carve_room<std::byte>(*arena, entries * row_bytes)
                                                         : carve<std::byte>(arena->memory, entries * row_bytes);
            if (!rows)
                return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
            std::size_t total = 0;
            us::dense::rows_span_t const target {rows, entries, dimensions, row_bytes, target_dtype};
            if (util::status_t const got = punned.verbs.get(punned.index, {&key, 1}, target, {&total, 1}, entries,
                                                            *executor);
                failed(got))
                return propagate_error(got, outcome), void();
            *arguments.vectors = {rows, row_bytes, dimensions, outputs_dtype};
            if (arguments.written) *arguments.written = util::min_of(total, entries);
            propagate_error(usearch_status_success_k, outcome, nullptr);
        });
    return prepared;
}

#pragma endregion Insertion and Search

#pragma region Resharding and Cursors

/** The variant of @p other when it shares the residency table of @p punned, so both are one dtype,
 *  class and residency; null otherwise. */
template <vendored_residency_t residency_>
inline static void* same_punned_index(punned_dense_index<residency_> const& punned,
                                      usearch_dense_index_handle_t const& other) noexcept {
    dense_verbs<residency_> const* const* const verbs = std::get_if<dense_verbs<residency_> const*>(&other.tables);
    return verbs && *verbs == &punned.verbs ? other.index : nullptr;
}

/** Whether every handle a reshard's @p arguments name is of the very variant @p punned is and is no
 *  view, and every target not among the sources is empty, waiting out the calls naming each first;
 *  false once @p outcome records why not. Every handle answers @c read_only_k before any answers
 *  @c config_mismatch_k, in the ruled order. */
template <vendored_residency_t residency_>
inline static bool accepts_dense_reshard(punned_dense_index<residency_> const& punned,
                                         usearch_dense_reshard_t const& arguments,
                                         usearch_outcome_t* outcome) noexcept {
    auto const accepts = [&](usearch_dense_index_t handle) noexcept {
        // Every dtype, class and residency has a table of its own, so another shape names another.
        if (!same_punned_index(punned, *handle))
            return propagate_error(usearch_status_config_mismatch_k, outcome,
                                   "Every handle must share the first source's residency, dtype and class");
        // Calls already naming the handle end first; the plan counts as its child from here.
        wait_other_calls(arguments, handle);
        return true;
    };
    // Each handle answers for its writes through its own table, so a view of another variant
    // refuses as read-only before any handle answers for its kind. A loaded NVMe handle refuses
    // insertions as unsupported yet takes a reshard's rewrite, so only a view refuses here.
    bool read_only = false;
    for (std::span<usearch_dense_index_t const> const listed : {std::span {arguments.sources, arguments.sources_count},
                                                                std::span {arguments.targets, arguments.targets_count}})
        for (usearch_dense_index_t const handle : listed)
            visit_punned(*handle, [&]<vendored_residency_t own_>(punned_dense_index<own_> own) noexcept {
                read_only |= own.verbs.serves_writes(own.index) == util::status_code_t::read_only_k;
            });
    if (read_only) return propagate_error(util::status_code_t::read_only_k, outcome);
    for (std::size_t source = 0; source != arguments.sources_count; ++source)
        if (!accepts(arguments.sources[source])) return false;
    for (std::size_t target = 0; target != arguments.targets_count; ++target) {
        usearch_dense_index_t const handle = arguments.targets[target];
        if (!accepts(handle)) return false;
        bool sourced = false;
        for (std::size_t source = 0; source != arguments.sources_count; ++source)
            sourced |= arguments.sources[source] == handle;
        if (!sourced && punned.verbs.size(handle->index))
            return propagate_error(usearch_status_config_mismatch_k, outcome, "A target must be a source or empty");
    }
    return true;
}

/** The variant a reshard's CPU class @p ceiling resolves to among @p verbs ' residency, as creating
 *  a handle with it would; @p verbs itself when it sets no ceiling. */
template <vendored_residency_t residency_>
inline static util::expected<dense_verbs<residency_> const*> ceiling_cpu_variant(
    dense_verbs<residency_> const& verbs, usearch_cpu_class_t const& ceiling) noexcept {
    if (util::stored_enum_value(ceiling) == usearch_cpu_class_unknown_k)
        return {&verbs, util::status_code_t::success_k};
    auto const [picked, status] = pick_cpu_ceiling(ceiling);
    if (failed(status)) return {nullptr, status};
    return {pick_cpu_variant<residency_>(cpu_ladder_t {}, verbs.dtype, picked), util::status_code_t::success_k};
}

/** Whether any of @p handles , all behind @p verbs , holds a shard on @p device. */
template <vendored_residency_t residency_>
inline static bool holds_shard_on(dense_verbs<residency_> const& verbs, std::span<usearch_dense_index_t const> handles,
                                  util::gpu_device_t const& device) noexcept {
    for (usearch_dense_index_t const handle : handles)
        for (std::size_t shard = 0; shard != verbs.shards_count(handle->index); ++shard)
            if (is_device_of<typename punned_dense_index<residency_>::executor_t>(
                    device, verbs.residency(handle->index, shard).device))
                return true;
    return false;
}

/** The variant the GPU class ceiling of the reshard @p arguments resolves to on @p ladder , over
 *  the devices holding a shard of any index it names, as creating a handle there would; the variant
 *  of @p punned without a ceiling. */
template <vendored_residency_t residency_, gpu_class_t... classes_>
inline static util::expected<dense_verbs<residency_> const*> ceiling_gpu_variant(
    punned_dense_index<residency_> const& punned, gpu_ladder<classes_...> ladder,
    usearch_dense_reshard_t const& arguments) noexcept {
    if (util::stored_enum_value(arguments.gpu_class_ceiling) == usearch_gpu_class_unknown_k)
        return {&punned.verbs, util::status_code_t::success_k};
    // A shard names its vendor's own ordinal, and a placement the listing's positions
    std::span<util::gpu_device_t const> const listed = gpu_devices();
    std::int32_t positions[3 * util::gpu_devices_capacity_k];
    std::size_t positions_count = 0;
    for (std::size_t position = 0; position != listed.size(); ++position)
        if (holds_shard_on(punned.verbs, {arguments.sources, arguments.sources_count}, listed[position]) ||
            holds_shard_on(punned.verbs, {arguments.targets, arguments.targets_count}, listed[position]))
            positions[positions_count++] = static_cast<std::int32_t>(position);
    auto const [placement, status] = resolve_placement({positions, positions_count}, arguments.gpu_class_ceiling);
    if (failed(status)) return {nullptr, status};
    return {pick_gpu_variant<residency_>(ladder, punned.verbs.dtype, placement), util::status_code_t::success_k};
}

/** The variant a reshard's class ceiling resolves to, one overload per residency. */
inline static util::expected<dense_verbs<vendored_residency_t::ram_k> const*> ceiling_variant(
    punned_dense_index<vendored_residency_t::ram_k> const& punned, usearch_dense_reshard_t const& arguments) noexcept {
    return ceiling_cpu_variant(punned.verbs, arguments.cpu_class_ceiling);
}
inline static util::expected<dense_verbs<vendored_residency_t::nvme_k> const*> ceiling_variant(
    punned_dense_index<vendored_residency_t::nvme_k> const& punned, usearch_dense_reshard_t const& arguments) noexcept {
    return ceiling_cpu_variant(punned.verbs, arguments.cpu_class_ceiling);
}
inline static util::expected<dense_verbs<vendored_residency_t::vram_nvidia_k> const*> ceiling_variant(
    punned_dense_index<vendored_residency_t::vram_nvidia_k> const& punned,
    usearch_dense_reshard_t const& arguments) noexcept {
    return ceiling_gpu_variant(punned, nvidia_ladder_t {}, arguments);
}
inline static util::expected<dense_verbs<vendored_residency_t::vram_amd_k> const*> ceiling_variant(
    punned_dense_index<vendored_residency_t::vram_amd_k> const& punned,
    usearch_dense_reshard_t const& arguments) noexcept {
    return ceiling_gpu_variant(punned, amd_ladder_t {}, arguments);
}
inline static util::expected<dense_verbs<vendored_residency_t::vram_apple_k> const*> ceiling_variant(
    punned_dense_index<vendored_residency_t::vram_apple_k> const& punned,
    usearch_dense_reshard_t const& arguments) noexcept {
    return ceiling_gpu_variant(punned, apple_ladder_t {}, arguments);
}

/** Whether a reshard's class ceiling resolves to the variant of @p punned: a ceiling its devices
 *  refuse answers as at creation, and one resolving to another variant answers
 *  @c config_mismatch_k; false once @p outcome records why not. */
template <vendored_residency_t residency_>
inline static bool places_as_handles(punned_dense_index<residency_> const& punned,
                                     usearch_dense_reshard_t const& arguments, usearch_outcome_t* outcome) noexcept {
    auto const [placed, status] = ceiling_variant(punned, arguments);
    if (failed(status)) return propagate_error(status, outcome);
    if (placed != &punned.verbs)
        return propagate_error(usearch_status_config_mismatch_k, outcome,
                               "The class ceiling resolves to another variant than the handles'");
    return true;
}

/** The variants behind the @p count handles @p others names, read in place. */
inline variants_view_t view_dense_variants(usearch_dense_index_t const* others, std::size_t count) noexcept {
    return {others, others ? count : 0, [](void const* handles, std::size_t position) noexcept -> void* {
                usearch_dense_index_t const* const typed = static_cast<usearch_dense_index_t const*>(handles);
                return typed[position]->index;
            }};
}

inline static prepared_call_t serve_dense_reshard(usearch_dense_reshard_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!accepts_plan(arguments, outcome) || !accepts_reshard_lists(arguments, outcome) ||
        rejects_expansion_factor(arguments.refine.expansion_factor, outcome))
        return prepared;
    // A live plan reads its own lists and keeps the table it was opened with.
    usearch_dense_reshard_plan_t const live = arguments.plan ? *arguments.plan : nullptr;
    usearch_dense_index_t const first = live ? nullptr : arguments.sources[0];
    visit_tables(
        [&]<vendored_residency_t residency_>(dense_verbs<residency_> const* verbs) noexcept {
            punned_dense_index<residency_> const punned {*verbs, first ? first->index : nullptr};
            if (first && !accepts_dense_reshard(punned, arguments, outcome)) return;
            if (first && !places_as_handles(punned, arguments, outcome)) return;
            typename punned_dense_index<residency_>::executor_t call_executor;
            typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                punned, arguments.executor, call_executor, outcome);
            if (!executor) return;
            std::size_t population = 0;
            for (std::size_t source = 0; first && source != arguments.sources_count; ++source)
                population += verbs->size(arguments.sources[source]->index);
            progress_ticks_t ticks {arguments.progress, population};
            reshard_options_t const options {arguments.ram,
                                             arguments.vram,
                                             arguments.nvme,
                                             arguments.shard_capacity,
                                             refine_config_of(arguments.refine),
                                             arguments.seed};
            auto const open_plan = [&]() noexcept {
                return verbs->reshard_plan_open(view_dense_variants(arguments.sources, arguments.sources_count),
                                                view_dense_variants(arguments.targets, arguments.targets_count),
                                                options, *executor);
            };
            publish_refined(arguments,
                            drive_planned(arguments, arguments.plan, verbs->reshard_plan,
                                          dense_variant_tables_t {verbs}, *executor, ticks, open_plan),
                            outcome);
        },
        first ? first->tables : live->held.tables);
    return prepared;
}

inline static prepared_call_t serve_dense_cursor_init(usearch_dense_cursor_init_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    *arguments.cursor = nullptr;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (arguments.starts_count && !arguments.starts)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The starts must name keys"), prepared;
    if (arguments.executor && !host_verbs().enter(&arguments.executor->lifetime))
        return propagate_error(usearch_status_uninitialized_k, outcome, "The executor is closed"), prepared;
    if (arguments.executor) prepared.entered = &arguments.executor->lifetime; // left once the outcome is final
    usearch_dense_index_handle_t& handle = *arguments.index;
    util::allocated_pointer<usearch_dense_cursor_handle_t, st::default_allocator_t> opened =
        util::allocate_unique<usearch_dense_cursor_handle_t>(st::default_allocator_t {}, handle.tables, &handle);
    if (!opened)
        return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to allocate the cursor"), prepared;
    util::status_t placed;
    visit_tables(
        [&](auto const* verbs) noexcept {
            using key_t = util::uuid128_t;
            static_assert(sizeof(key_t) == sizeof(usearch_key_t), "Start keys cross as the walk reads them");
            std::span<key_t const> const starts {reinterpret_cast<key_t const*>(arguments.starts),
                                                 arguments.starts_count};
            auto const [walk, status] = verbs->cursor_init(
                handle.index, starts, util::forkunion_allocator_t {memory_domain_of(arguments.executor)});
            opened->walk = walk;
            placed = status;
        },
        handle.tables);
    if (failed(placed)) return propagate_error(placed, outcome), prepared;
    *arguments.cursor = opened.release();
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_dense_cursor_next(usearch_dense_cursor_next_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    std::size_t const wanted = arguments.wanted;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (!arguments.cursor)
        return propagate_error(usearch_status_uninitialized_k, outcome, "The cursor must not be null"), prepared;
    if (arguments.index != arguments.cursor->opened_on)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The cursor was opened on another index"),
               prepared;
    fu::standard_atomic_ref<util::u32_t> const busy {arguments.cursor->busy};
    if (busy.fetch_test_and_set_bit(0, std::memory_order_acquire))
        return propagate_error(usearch_status_contended_k, outcome, "Another pull is still running on the cursor"),
               prepared;
    // A handle never changes its variant, so it is still the one the cursor opened on.
    visit_punned(
        *arguments.index, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
            using key_t = typename dense_verbs<residency_>::key_t;
            static_assert(sizeof(key_t) == sizeof(usearch_key_t), "Keys land in the arena as the walk reads them");
            usearch_arena_handle_t* const arena = rewind_arena(
                arguments.arena, arguments.executor,
                staging_residency(arguments.arena, punned.verbs.residency(punned.index, 0)), {}, outcome);
            if (!arena) return;
            if (!wanted) return propagate_error(usearch_status_success_k, outcome, nullptr), void();
            typename punned_dense_index<residency_>::executor_t call_executor;
            typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                punned, arguments.executor, call_executor, outcome);
            if (!executor) return;
            usearch_key_t* const keys = carve<usearch_key_t>(host_pages_t {*arena}, wanted);
            if (!keys)
                return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
            std::span<key_t> const identities {reinterpret_cast<key_t*>(keys), wanted};
            links_outputs_t links {arena->memory};
            if (arguments.links && failed(links.open()))
                return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
            auto const [read, read_status] = punned.verbs.cursor_next(punned.index, arguments.cursor->walk, identities,
                                                                      arguments.links ? &links : nullptr, *executor);
            if (failed(read_status)) return propagate_error(read_status, outcome), void();
            auto const [published_keys, published_keys_status] = publish(*arena, keys, read);
            auto const [published_links, published_links_status] = publish_links(*arena, links);
            if (util::status_t const drained_status = uploaded(
                    *arena, first_failure({published_keys_status, published_links_status}));
                failed(drained_status))
                return propagate_error(drained_status, outcome), void();
            if (arguments.links) *arguments.links = published_links;
            if (read) {
                *arguments.keys = {published_keys, sizeof(usearch_key_t)};
                *arguments.written = read;
            }
            propagate_error(usearch_status_success_k, outcome, nullptr);
        });
    busy.clear_bits(1, std::memory_order_release);
    return prepared;
}

inline static prepared_call_t serve_dense_sample(usearch_dense_sample_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (!accepts_sample(arguments, outcome)) return prepared;
    visit_punned(
        *arguments.index, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
            using key_t = typename dense_verbs<residency_>::key_t;
            typename punned_dense_index<residency_>::executor_t call_executor;
            typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                punned, arguments.executor, call_executor, outcome);
            if (!executor) return;
            // The draws land on the arena's host pages wherever it lives; a device index
            // refuses them below.
            usearch_arena_handle_t* const arena = rewind_arena(
                arguments.arena, arguments.executor, punned.verbs.residency(punned.index, 0),
                {arguments.shown.data, arguments.shown_coordinates.data, arguments.focus.data}, outcome);
            if (!arena) return;
            auto const [inputs, view_status] = view_sample<key_t>(arguments, arena->memory);
            auto const [staging, carve_status] = carve_sample(arena->memory, arguments.wanted);
            if (failed(view_status) || failed(carve_status))
                return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
            util::sample_config_t const config {arguments.seed, arguments.expansion_factor};
            auto const [sampled, status] = punned.verbs.sample(punned.index, inputs, staging.template outputs<key_t>(),
                                                               config, *executor);
            if (failed(status)) return propagate_error(status, outcome), void();
            progress_ticks_t ticks {arguments.progress, arguments.wanted};
            if (sampled.written && ticks(sampled.written, arguments.wanted) == util::continuation_t::cancel_k)
                return propagate_error(usearch_status_cancelled_k, outcome, "The caller's handler stopped the work"),
                       void();
            publish_sample(arguments, staging, sampled);
            propagate_error(usearch_status_success_k, outcome, nullptr);
        });
    return prepared;
}

inline static prepared_call_t serve_dense_search_stream_init(usearch_dense_search_stream_init_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    *arguments.stream = nullptr;
    propagate_error(usearch_status_unsupported_k, outcome, "No residency streams matches yet");
    return prepared;
}

inline static prepared_call_t serve_dense_search_stream_next(usearch_dense_search_stream_next_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.stream)
        return propagate_error(usearch_status_uninitialized_k, outcome, "The stream must not be NULL"), prepared;
    propagate_error(usearch_status_unsupported_k, outcome, "No residency streams matches yet");
    return prepared;
}

#pragma endregion Resharding and Cursors

#pragma region Serialization and Introspection

inline static prepared_call_t serve_dense_save(usearch_dense_save_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (!arguments.path.data || !arguments.path.length)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The path must not be empty"), prepared;
    visit_punned(
        *arguments.index, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
            typename punned_dense_index<residency_>::executor_t call_executor;
            typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                punned, arguments.executor, call_executor, outcome);
            if (!executor) return;
            progress_ticks_t ticks {arguments.progress, 0};
            propagate_error(punned.verbs.save(punned.index, as_text(arguments.path), *executor, ticks), outcome);
        });
    return prepared;
}

inline static prepared_call_t serve_dense_save_buffer(usearch_dense_save_buffer_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (rejects_index(arguments.index, outcome)) return prepared;
    visit_punned(*arguments.index,
                 [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
                     usearch_arena_handle_t* const arena = rewind_arena(
                         arguments.arena, arguments.executor, punned.verbs.residency(punned.index, 0), {}, outcome);
                     if (!arena) return;
                     typename punned_dense_index<residency_>::executor_t call_executor;
                     typename punned_dense_index<residency_>::executor_t* const executor = executor_of(
                         punned, arguments.executor, call_executor, outcome);
                     if (!executor) return;
                     progress_ticks_t ticks {arguments.progress, 0};
                     save_into_arena(
                         *arena, punned.verbs.storage_requirements(punned.index),
                         [&](util::bytes_span_t checkpoint) noexcept {
                             return punned.verbs.save_buffer(punned.index, checkpoint, *executor, ticks);
                         },
                         *arguments.monolith, outcome);
                 });
    return prepared;
}

inline static prepared_call_t serve_dense_metadata_read(usearch_dense_metadata_read_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.path.data || !arguments.path.length)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The path must not be empty"), prepared;
    // Through the medium a view reads, since a generic char node maps nothing and reports no size.
    auto const [source, status] = util::nvme_read_metadata<fu::standard_yield_t>(as_text(arguments.path));
    if (failed(status)) return propagate_error(status, outcome), prepared;
    adopt_metadata(source, arguments.metadata);
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_dense_metadata_read_buffer(
    usearch_dense_metadata_read_buffer_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (!arguments.buffer.data || !arguments.buffer.length)
        return propagate_error(usearch_status_invalid_argument_k, outcome, "The buffer must not be empty"), prepared;
    auto const [source, status] = util::safegraphs_read_metadata(as_bytes(arguments.buffer));
    if (failed(status)) return propagate_error(status, outcome), prepared;
    adopt_metadata(source, arguments.metadata);
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

inline static prepared_call_t serve_dense_describe(usearch_dense_describe_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    if (rejects_index(arguments.index, outcome)) return prepared;
    usearch_dense_index_handle_t const& handle = *arguments.index;
    visit_punned(handle, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
        usearch_dense_index_description_t& description = *arguments.description;
        us::dense::geometry_t const geometry = punned.verbs.geometry(punned.index);
        description.metadata = {usearch_metric_of(punned.verbs.kernel(punned.index)),
                                usearch_dtype_of(punned.verbs.dtype), geometry.dimensions,
                                static_cast<std::size_t>(geometry.connectivity)};
        description.size = punned.verbs.size(punned.index);
        description.capacity = punned.verbs.capacity(punned.index);
        description.memory_usage = punned.verbs.memory_usage(punned.index);
        description.cpu_class = static_cast<usearch_cpu_class_t>(punned.verbs.cpu_class);
        description.gpu_class = static_cast<usearch_gpu_class_t>(punned.verbs.gpu_class);
        description.shards_count = punned.verbs.shards_count(punned.index);
        description.load_path = punned.verbs.load_path(punned.index);
    });
    propagate_error(usearch_status_success_k, outcome, nullptr);
    return prepared;
}

#pragma endregion Serialization and Introspection

#pragma region Linear Algebra

/** The tape of @p count queries, @p stride pairs of room each, carved where @p arena hands outputs
 *  out, on its device when it has one and on its host pages otherwise, its first offset zeroed
 *  there; the verbs hand every window of it the whole keys and scores with its own offsets. */
inline static util::expected<products_tape_t> carve_products_tape(usearch_arena_handle_t& arena, std::size_t count,
                                                                  std::size_t stride) noexcept {
    using key_t = util::uuid128_t;
    static_assert(sizeof(key_t) == sizeof(usearch_key_t), "Keys land in the arena as the walk writes them");
    if (util::wraps_on_multiply(count, stride)) return {products_tape_t {}, util::status_code_t::overflow_k};
    std::size_t const room = count * stride;
    products_tape_t tape;
    tape.stride = stride;
    std::size_t const base = 0;
    std::size_t* offsets = nullptr;
    key_t* keys = nullptr;
    usearch_distance_t* scores = nullptr;
    if (arena.device_memory) {
        offsets = carve<std::size_t>(arena.device_memory, count + 1);
        keys = carve<key_t>(arena.device_memory, room);
        scores = carve<usearch_distance_t>(arena.device_memory, room);
    }
    else {
        offsets = carve<std::size_t>(arena.memory, count + 1);
        keys = carve<key_t>(arena.memory, room);
        scores = carve<usearch_distance_t>(arena.memory, room);
    }
    if (!offsets || (room && (!keys || !scores))) return {tape, util::status_code_t::out_of_memory_k};
    tape.offsets = {offsets, count + 1};
    tape.keys = {keys, room};
    tape.scores = {scores, room};
    if (!arena.device_memory) {
        tape.offsets.front() = base;
        return {tape, util::status_code_t::success_k};
    }
    return {tape, drained(arena, arena.device_memory.upload(gpus_of(arena), offsets, &base, sizeof(base)))};
}

/** The C tape over @p tape once every query published, where @p arena hands outputs out: the pairs
 *  @p written across the queries, no keys or scores for none, once its transfers drained. */
inline static util::expected<usearch_matches_tape_view_t> publish_products_tape(usearch_arena_handle_t& arena,
                                                                                products_tape_t const& tape,
                                                                                std::size_t written) noexcept {
    auto const [offsets, offsets_status] = publish(arena, tape.offsets.data(), tape.offsets.size());
    auto const [keys, keys_status] = publish(arena, written ? tape.keys.data() : nullptr, written);
    auto const [scores, scores_status] = publish(arena, written ? tape.scores.data() : nullptr, written);
    util::status_t published = first_failure({offsets_status, keys_status, scores_status});
    if (offsets != tape.offsets.data()) published = drained(arena, published);
    return {{reinterpret_cast<usearch_key_t const*>(keys), scores, offsets}, published};
}

inline static prepared_call_t serve_dense_multiply(usearch_dense_multiply_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    std::size_t const count = arguments.count;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (rejects_expansion_factor(arguments.expansion_factor, outcome, arguments.traversal) ||
        rejects_columns(*arguments.index, count, arguments.left.columns, outcome))
        return prepared;
    predicate_t const predicate = predicate_of(arguments.predicate);
    visit_punned(
        *arguments.index, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
            arena_residency_t const residency = punned.verbs.residency(punned.index, 0);
            if (!accepts_traversal(residency, arguments.traversal, arguments.predicate, outcome)) return;
            if (punned.verbs.kernel(punned.index) != nk_kernel_dot_k)
                return propagate_error(usearch_status_config_mismatch_k, outcome,
                                       "A product is a dot, so the kind must be inner product"),
                       void();
            usearch_arena_handle_t* const arena = rewind_arena(arguments.arena, arguments.executor, residency,
                                                               {arguments.left.data}, outcome);
            if (!arena) return;
            if (!count) return propagate_error(usearch_status_success_k, outcome, nullptr), void();
            // The scored counts stay on the host, where the written and required totals sum.
            std::size_t* const scored = carve<std::size_t>(arena->memory, count);
            if (!scored)
                return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
            products_tape_t tape;
            // Every query keeps up to `width` of the pairs its walks scored, from its offset.
            auto walk = [&](std::size_t width, usearch_progress_t progress) noexcept {
                auto const [carved, carve_status] = carve_products_tape(*arena, count, width);
                if (failed(carve_status)) return propagate_error(carve_status, outcome);
                tape = carved;
                auto sink = [&](us::dense::rows_view_t chunk_rows,
                                typename punned_dense_index<residency_>::executor_t& executor, search_config_t config,
                                std::size_t resolved, std::size_t taking) noexcept {
                    products_tape_t const window {tape.keys, tape.scores, tape.offsets.subspan(resolved, taking + 1),
                                                  width};
                    return punned.verbs.multiply(punned.index, chunk_rows, window, {scored + resolved, taking}, config,
                                                 predicate, executor);
                };
                return for_each_dense_chunk(punned, arguments.executor, count, arguments.left, 1,
                                            search_config_of(arguments.expansion_factor, arguments.traversal), progress,
                                            arguments.stats, outcome, sink);
            };
            // Keeping every pair needs the widest query first, which only a counting walk can tell.
            std::size_t width = arguments.wanted;
            if (!width) {
                if (!walk(0, usearch_progress_t {})) return;
                for (std::size_t const query_scored : std::span {scored, count})
                    width = util::max_of(width, query_scored);
            }
            if (!walk(width, arguments.progress)) return;
            std::size_t written = 0, required = 0;
            for (std::size_t const query_scored : std::span {scored, count})
                written += util::min_of(query_scored, width), required += query_scored;
            auto const [products, publish_status] = publish_products_tape(*arena, tape, written);
            if (failed(publish_status)) return propagate_error(publish_status, outcome), void();
            *arguments.products = products;
            if (arguments.written) *arguments.written = written;
            if (arguments.required) *arguments.required = required;
            propagate_error(usearch_status_success_k, outcome, nullptr);
        });
    return prepared;
}

inline static prepared_call_t serve_dense_maxsim(usearch_dense_maxsim_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    std::size_t const count = arguments.count, rows_per_query = arguments.rows_per_query;
    if (rejects_index(arguments.index, outcome)) return prepared;
    if (!arguments.query_offsets && !rows_per_query)
        return propagate_error(usearch_status_shape_mismatch_k, outcome, "Every query needs at least one row"),
               prepared;
    if (rejects_expansion_factor(arguments.expansion_factor, outcome, arguments.traversal)) return prepared;
    predicate_t const predicate = predicate_of(arguments.predicate);
    visit_punned(*arguments.index, [&]<vendored_residency_t residency_>(
                                       punned_dense_index<residency_> punned) noexcept {
        arena_residency_t const residency = punned.verbs.residency(punned.index, 0);
        ranked_hints_view_t hints;
        if (!hints_of_view(arguments.hints, count, residency, hints, outcome) ||
            !accepts_traversal(residency, arguments.traversal, arguments.predicate, outcome))
            return;
        if (punned.verbs.kernel(punned.index) != nk_kernel_dot_k)
            return propagate_error(usearch_status_config_mismatch_k, outcome,
                                   "Late interaction sums maxima over logits, so the kind must be inner product"),
                   void();
        usearch_arena_handle_t* const arena = rewind_arena(arguments.arena, arguments.executor, residency,
                                                           {arguments.queries.data}, outcome);
        if (!arena) return;
        if (!count) return propagate_error(usearch_status_success_k, outcome, nullptr), void();
        // Uniform queries become offsets in the arena, so every residency reads one layout.
        std::size_t* const uniform = arguments.query_offsets ? nullptr : carve<std::size_t>(arena->memory, count + 1);
        if (!arguments.query_offsets && !uniform)
            return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
        for (std::size_t query = 0; uniform && query != count + 1; ++query) uniform[query] = query * rows_per_query;
        std::span<std::size_t const> const query_offsets {arguments.query_offsets ? arguments.query_offsets : uniform,
                                                          count + 1};
        std::size_t longest = 0;
        for (std::size_t query = 0; query != count; ++query) {
            if (query_offsets[query + 1] <= query_offsets[query])
                return propagate_error(usearch_status_shape_mismatch_k, outcome, "Every query needs at least one row"),
                       void();
            longest = util::max_of(longest, query_offsets[query + 1] - query_offsets[query]);
        }
        if (rejects_columns(*arguments.index, query_offsets.back(), arguments.queries.columns, outcome)) return;
        usearch_rows_view_t const& rows = arguments.queries;
        if (!rows.data)
            return propagate_error(usearch_status_invalid_argument_k, outcome, "The rows must name storage"), void();
        nk_dtype_t const source_dtype = rows_dtype_of(rows.dtype, rows.columns, outcome);
        if (source_dtype == nk_dtype_unknown_k) return;
        if (rows.stride && rows.stride < us::dense::packed_bytes(source_dtype, rows.columns))
            return propagate_error(usearch_status_unsupported_layout_k, outcome, "The stride is shorter than one row"),
                   void();
        typename punned_dense_index<residency_>::executor_t call_executor;
        typename punned_dense_index<residency_>::executor_t* const executor = executor_of(punned, arguments.executor,
                                                                                          call_executor, outcome);
        if (!executor) return;
        // A zero `wanted` keeps every key a query scores, which the tape holds room for: every key
        // under a scan, else every row's breadth on every shard, of the longest query.
        std::size_t const wanted = arguments.wanted;
        std::size_t stride = wanted;
        if (!wanted && arguments.traversal == usearch_traversal_scan_k) stride = punned.verbs.size(punned.index);
        else if (!wanted) {
            std::size_t const connectivity = punned.verbs.geometry(punned.index).connectivity;
            std::size_t const breadth = arguments.expansion_factor ? arguments.expansion_factor
                                                                   : util::default_expansion_factor(connectivity);
            std::size_t const shards = punned.verbs.shards_count(punned.index);
            if (util::wraps_on_multiply(longest, shards) || util::wraps_on_multiply(longest * shards, breadth))
                return propagate_error(usearch_status_overflow_k, outcome, "The products overflow the address space"),
                       void();
            stride = longest * shards * breadth;
        }
        auto const [tape, carve_status] = carve_products_tape(*arena, count, stride);
        if (failed(carve_status)) return propagate_error(carve_status, outcome), void();
        // The scored counts and each chunk's rebased offsets stay on the host.
        std::size_t* const scored = carve<std::size_t>(arena->memory, count);
        std::size_t* const rebased = carve<std::size_t>(arena->memory, count + 1);
        if (!scored || !rebased)
            return propagate_error(usearch_status_out_of_memory_k, outcome, "Failed to grow the arena"), void();
        search_config_t const config = search_config_of(arguments.expansion_factor, arguments.traversal);
        us::dense::rows_view_t const all = rows_of(rows, query_offsets.back());
        progress_ticks_t ticks {arguments.progress, count};
        std::size_t const step = ticks.slice();
        for (std::size_t first = 0; first != count;) {
            std::size_t const taking = util::min_of(step, count - first), first_row = query_offsets[first];
            for (std::size_t query = 0; query <= taking; ++query)
                rebased[query] = query_offsets[first + query] - first_row;
            products_tape_t const window {tape.keys, tape.scores, tape.offsets.subspan(first, taking + 1), stride};
            nk::range_t const chunk_range = nk::range(first, first + taking);
            ranked_hints_view_t const chunk_hints = hints.counts.empty()
                                                        ? ranked_hints_view_t {}
                                                        : ranked_hints_view_t {hints.keys[chunk_range, nk::slice],
                                                                               hints.counts.subspan(first, taking)};
            maxsim_queries_view_t const queries {all.slice(first_row, rebased[taking]),
                                                 {rebased, taking + 1},
                                                 chunk_hints};
            if (!crossed(punned.verbs.maxsim(punned.index, queries, window, {scored + first, taking}, wanted, config,
                                             predicate, *executor),
                         arguments.stats, outcome))
                return;
            first += taking;
            if (ticks(first, count) == util::continuation_t::cancel_k)
                return propagate_error(usearch_status_cancelled_k, outcome, "The handler stopped the call"), void();
        }
        std::size_t written = 0, required = 0;
        for (std::size_t const query_scored : std::span {scored, count})
            written += util::min_of(query_scored, stride), required += query_scored;
        auto const [matches, publish_status] = publish_products_tape(*arena, tape, written);
        if (failed(publish_status)) return propagate_error(publish_status, outcome), void();
        *arguments.matches = matches;
        if (arguments.written) *arguments.written = written;
        if (arguments.required) *arguments.required = required;
        propagate_error(usearch_status_success_k, outcome, nullptr);
    });
    return prepared;
}

#pragma endregion Linear Algebra
