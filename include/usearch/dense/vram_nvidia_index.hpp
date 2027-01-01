/**
 *  @file include/usearch/dense/vram_nvidia_index.hpp
 *  @author Ash Vardanian
 *  @date July 22, 2026
 *  @brief Vector Search index for a single uniform latency memory space on NVIDIA GPUs.
 *
 *  The host face of the NVIDIA family, compiled by any C++ compiler: it fills the plain argument
 *  records of @c vram_index.hpp and launches the kernels of @c vram_nvidia_index.cuh by name
 *  through the driver table its storage holds, so it never sees a kit, a shared view or the CUDA
 *  runtime. Every kernel is one instantiation of @c cuda_kernel, for the walks basic graphs share,
 *  or of @c cuda_dense_kernel, for the rest, both over five arguments - the kernel, the capability
 *  ceiling, the dtype, the register rung and the attend sink - so @c vram_kernel_symbol spells its
 *  symbol here from those arguments alone, and one fatbin per class, which the face's kernels type
 *  names, covers every dtype.
 */
#pragma once

#include <cstddef> // `std::size_t`

#include <bit>         // `std::bit_ceil` - the lanes sharing a row
#include <type_traits> // `std::is_same_v` - which heads a walk stages
#include <utility>     // `std::forward` - a forwarded predicate

#include <numkong/capabilities.h> // `nk_kernel_kind_t` & the kernel-kind constants
#include <numkong/cast/serial.h>  // `nk_cast_plan_serial_` - the device casts' plans
#include <numkong/types.hpp>      // `nk::type_for` - the stored scalar of a dtype

#include "usearch/utilities/types.hpp"
#include "usearch/utilities/vram_device.hpp" // `vram_kernel_symbol` - a kernel's symbol
#include "usearch/utilities/vram_nvidia_device.hpp"
#include "usearch/utilities/vram_shards.hpp" // `vram_shard_fanout` - befriended to read the shards
#include "usearch/dense/types.hpp"
#include "usearch/dense/vram_index.hpp"

namespace unum::usearch::dense {

#pragma region Kernels

/** Blocks of @p kernel on its @p slots rung resident per multiprocessor under @p capability_ over
 *  @p dtype_ - the register budget its launch bounds set, the load window its body sizes, and its
 *  grid's share of every multiprocessor: three for the builders up to eight slots and two past
 *  them, the back-links riding their grid and arena, the most whose share of the register file
 *  holds the walk and its selection without spilling; a walk's by its rung; three for the scan, the
 *  most whose share of the register file holds its tile's sums without spilling; one for a round's
 *  gather and restitch, each block taking the multiprocessor's tile budget; eight for the health
 *  check, the sweeps and split passes striding the graph, oversubscribed so enough rows stay in
 *  flight; and one for the rest, whose grids follow their work. */
template <nk_capability_t capability_, nk_dtype_t dtype_>
constexpr u32_t cuda_resident_blocks(vram_kernel_t kernel, u32_t slots) noexcept {
    switch (kernel) {
    // Three blocks' budget spills the 16-slot walks, and the back-links ride their walks' grids.
    case vram_kernel_t::insert_k:
    case vram_kernel_t::back_link_k:
    case vram_kernel_t::refine_k: return slots <= 8 ? 3 : 2;
    case vram_kernel_t::search_k: return slots <= 8 ? 4 : 3;
    // A gather's or restitch's block takes the multiprocessor's tile budget, so one is resident.
    case vram_kernel_t::gather_neighborhoods_k:
    case vram_kernel_t::restitch_k: return 1;
    case vram_kernel_t::health_expand_k:
    case vram_kernel_t::health_recheck_k:
    case vram_kernel_t::health_islands_k:
    case vram_kernel_t::island_components_k:
    case vram_kernel_t::health_count_links_k:
    case vram_kernel_t::label_islands_k:
    case vram_kernel_t::rebase_links_k:
    case vram_kernel_t::reachability_sweep_k:
    case vram_kernel_t::reachability_back_sweep_k:
    case vram_kernel_t::reached_in_links_k:
    case vram_kernel_t::partition_propose_k:
    case vram_kernel_t::partition_count_k:
    case vram_kernel_t::partition_accept_k:
    case vram_kernel_t::partition_picked_k:
    case vram_kernel_t::split_links_k: return 8;
    default: return 1;
    }
}

template <nk_capability_t capability_, nk_dtype_t dtype_>
constexpr u32_t cuda_resident_blocks(vram_dense_kernel_t kernel, u32_t slots) noexcept {
    switch (kernel) {
    // Folds re-select as the refine does, on its budget and its arena.
    case vram_dense_kernel_t::fold_k: return slots <= 8 ? 3 : 2;
    case vram_dense_kernel_t::search_indexer_k:
    case vram_dense_kernel_t::multiply_k: return slots <= 8 ? 4 : 3;
    case vram_dense_kernel_t::scan_k: return 3;
    // An attend's sink keeps per-head state, which spills at 8 slots under four blocks' budget.
    case vram_dense_kernel_t::attend_k: return slots <= 4 ? 4 : 3;
    case vram_dense_kernel_t::derive_norms_k:
    case vram_dense_kernel_t::narrow_vectors_k:
    case vram_dense_kernel_t::split_nodes_k: return 8;
    default: return 1;
    }
}

/** Every instantiation of @c cuda_dense_kernel one dtype exports bar the attends, which the device
 *  pass instantiates and the host looks up as it loads the fatbin. */
inline constexpr vram_rung<vram_dense_kernel_t> cuda_dense_rungs[] = {
    {vram_dense_kernel_t::search_indexer_k, 0},
    {vram_dense_kernel_t::search_indexer_k, 2},
    {vram_dense_kernel_t::search_indexer_k, 4},
    {vram_dense_kernel_t::search_indexer_k, 8},
    {vram_dense_kernel_t::search_indexer_k, 16},
    {vram_dense_kernel_t::scan_k, 0},
    {vram_dense_kernel_t::merge_ranges_k, 0},
    {vram_dense_kernel_t::multiply_k, 0},
    {vram_dense_kernel_t::multiply_k, 2},
    {vram_dense_kernel_t::multiply_k, 4},
    {vram_dense_kernel_t::multiply_k, 8},
    {vram_dense_kernel_t::multiply_k, 16},
    {vram_dense_kernel_t::fold_k, 0},
    {vram_dense_kernel_t::derive_norms_k, 0},
    {vram_dense_kernel_t::resolve_matches_k, 0},
    {vram_dense_kernel_t::merge_matches_k, 0},
    {vram_dense_kernel_t::narrow_vectors_k, 0},
    {vram_dense_kernel_t::split_nodes_k, 0},
    {vram_dense_kernel_t::gather_vectors_k, 0},
    {vram_dense_kernel_t::resolve_products_k, 0},
    {vram_dense_kernel_t::nominate_keys_k, 0},
    {vram_dense_kernel_t::maxsim_rescore_k, 0},
    {vram_dense_kernel_t::maxsim_fold_k, 0},
    {vram_dense_kernel_t::top_k_k, 0},
};

/** The rungs every walk family, attends included, is instantiated over. */
inline constexpr u32_t cuda_walk_rungs[] = {0, 2, 4, 8, 16};

/** Whether kernels under @p capability wait on their stream predecessor at entry, so their launches
 *  may overlap its drain: programmatic dependent launch, Hopper on. */
constexpr bool cuda_overlaps_launches(nk_capability_t capability) noexcept {
    return (capability & (nk_cap_hopper_k | nk_cap_blackwell_k | nk_cap_blackwellrtx_k)) != 0;
}

/** Whether @p kernel walks, scoring its batches through the schedule, which may gather their rows
 *  through the tensor map the kernel's arguments hold. */
constexpr bool cuda_gathers_rows(vram_kernel_t kernel) noexcept {
    return kernel == vram_kernel_t::insert_k || kernel == vram_kernel_t::search_k;
}

constexpr bool cuda_gathers_rows(vram_dense_kernel_t kernel) noexcept {
    switch (kernel) {
    case vram_dense_kernel_t::search_indexer_k:
    case vram_dense_kernel_t::multiply_k:
    case vram_dense_kernel_t::attend_k: return true;
    default: return false;
    }
}

/** The one argument every NVIDIA dense kernel takes: the records every vendor's kernels read, and
 *  the vectors matrix as the tensor map a walk may gather its rows through. */
struct cuda_arguments_t {
    vram_arguments_t records;
    cuda_rows_map_t rows_map;
};

/** Spells every kernel of one dtype's fatbin for a @c cuda_kernel_table_t, bar the attends, which
 *  are looked up at their launch: the shared kernels in @ref vram_kernel_t order, then the dense
 *  ones in @ref vram_dense_kernel_t order, each by its rung; only the rungs the device pass
 *  instantiates are required, the rest stay null. */
struct cuda_dense_kernel_speller_t {
    using symbol_t = vram_kernel_symbol_t;

    /** The capability the fatbin compiled under and the dtype its kernels walk. */
    nk_capability_t capability;
    nk_dtype_t dtype;

    /** Positions the shared kernels take before the dense ones. */
    inline static constexpr std::size_t shared_count_k = static_cast<std::size_t>(vram_kernel_t::count_k) *
                                                         gpu_rungs_per_kernel_k;

    static constexpr std::size_t count() noexcept {
        return shared_count_k + static_cast<std::size_t>(vram_dense_kernel_t::count_k) * gpu_rungs_per_kernel_k;
    }

    /** The position of @p kernel on its @p slots rung. */
    static constexpr std::size_t index(vram_kernel_t kernel, u32_t slots) noexcept {
        return static_cast<std::size_t>(kernel) * gpu_rungs_per_kernel_k + gpu_rung_index(slots);
    }
    static constexpr std::size_t index(vram_dense_kernel_t kernel, u32_t slots) noexcept {
        return shared_count_k + static_cast<std::size_t>(kernel) * gpu_rungs_per_kernel_k + gpu_rung_index(slots);
    }

    /** The slots of rung @p rung, inverting @c gpu_rung_index: none for the arena frontier, then
     *  2, 4, 8 and 16. */
    static constexpr u32_t slots_of(std::size_t rung) noexcept { return rung ? 1u << rung : 0u; }

    void spell(symbol_t& symbol, std::size_t position) const noexcept {
        if (position < shared_count_k)
            vram_kernel_symbol(symbol, "dense", "cuda_kernel", "cuda_arguments_t",
                               static_cast<vram_kernel_t>(position / gpu_rungs_per_kernel_k), capability, dtype,
                               slots_of(position % gpu_rungs_per_kernel_k), itanium_type<void> {});
        else {
            std::size_t const dense = position - shared_count_k;
            vram_kernel_symbol(symbol, "dense", "cuda_dense_kernel", "cuda_arguments_t",
                               static_cast<vram_dense_kernel_t>(dense / gpu_rungs_per_kernel_k), capability, dtype,
                               slots_of(dense % gpu_rungs_per_kernel_k), itanium_type<void> {});
        }
    }

    /** Whether the device pass instantiates the kernel at @p position. */
    static constexpr bool required(std::size_t position) noexcept {
        if (position < shared_count_k) {
            for (vram_rung<vram_kernel_t> const rung : vram_rungs)
                if (index(rung.kernel, rung.slots) == position) return true;
            return false;
        }
        for (vram_rung<vram_dense_kernel_t> const rung : cuda_dense_rungs)
            if (index(rung.kernel, rung.slots) == position) return true;
        return false;
    }
};

#pragma endregion Kernels

/** The NVIDIA dense shard's kernels: the loaded fatbin and the hooks its @c vram_shard_core
 *  calls to load, launch and stage them, each reading the core it is handed. */
template <nk_dtype_t vector_dtype_, typename kernels_type_, typename wait_type_, typename cache_hints_type_,
          typename vectors_allocator_type_, typename neighbors_allocator_type_, typename traversals_allocator_type_,
          typename key_type_, typename key_hash_type_>
struct vram_nvidia_kernels {

    /** The capabilities the kernels compiled under, as the binary holding them states. */
    inline static constexpr nk_capability_t capability_k = kernels_type_::capability_k;

    using core_t = vram_shard_core<cuda_vendor_t, vram_nvidia_kernels, vector_dtype_, cache_hints_type_, wait_type_,
                                   vectors_allocator_type_, neighbors_allocator_type_, traversals_allocator_type_,
                                   key_type_, key_hash_type_>;
    using scalar_t = typename nk::type_for<vector_dtype_>::type;
    using dot_output_t = typename scalar_t::dot_output_t;
    using dot_t = typename dot_output_t::raw_t;
    using norms_t = vector_norms<scalar_t>;
    using traversal_context_t = cuda_vendor_t::traversal_context<traversals_allocator_type_>;
    using frontier_kind_t = vram_frontier_kind_t;
    using search_result_t = dense::search_result_t;
    using refine_config_t = dense::refine_config_t;
    using attend_heads_t = vram_attend_heads_t;

    /** The kernels every shard of this dtype launches on one device, which its executor stream
     *  loads at the first ask and keeps. */
    using kernel_table_t = cuda_vendor_t::kernel_table_t;

    /** The table of this dtype's fatbin on @p context 's stream, or on @p stream, loaded there at
     *  the first ask; every verb resolves it once per call. */
    static expected<kernel_table_t const*> kernel_table_of(traversal_context_t const& context) noexcept {
        return context.table_of(kernels_type_::bytes(), cuda_dense_kernel_speller_t {capability_k, vector_dtype_});
    }
    static expected<kernel_table_t const*> kernel_table_of(cuda_executor_t::stream_t const& stream) noexcept {
        return stream.kernels->table_of(stream.handle.api(), static_cast<int>(stream.ordinal), kernels_type_::bytes(),
                                        cuda_dense_kernel_speller_t {capability_k, vector_dtype_});
    }

    /** A mapped part a load reads, through cuFile where its file registered. */
    using part_source_t = cuda_part_source_t;

    /** Reads a load's steps of a part cuFile registered into two device staging slots, which the
     *  core's load plan alternates between while the other slot's copies run. */
    struct part_reader_t {

        part_reader_t() noexcept = default;
        part_reader_t(part_reader_t&& other) noexcept
            : staging_(std::move(other.staging_)), sources_(other.sources_),
              cufile_(std::exchange(other.cufile_, nullptr)), slot_bytes_(other.slot_bytes_) {}
        part_reader_t& operator=(part_reader_t&&) = delete;
        part_reader_t(part_reader_t const&) = delete;
        part_reader_t& operator=(part_reader_t const&) = delete;
        ~part_reader_t() noexcept {
            // Staging cuFile still holds is never freed.
            if (cufile_ && cufile_->buffer_deregister(staging_.get()).error != cufile_success_k) abandon();
        }

        /** Gives the staging up, neither deregistered nor freed, as the device or cuFile may still
         *  reach it. */
        void abandon() noexcept {
            cufile_ = nullptr;
            [[maybe_unused]] byte_t* const abandoned = staging_.release();
        }

        /** Whether the staging slots opened, so a step waits for its slot to drain. */
        explicit operator bool() const noexcept { return staging_ != nullptr; }

        /**
         *  @brief Opens the staging on @p stream once one of @p sources registered: one slot per
         *      step up to two, each holding @p step_rows rows of every column @p column_row_bytes
         *      sizes, and registers it with cuFile.
         *
         *  cuFile reads into an unregistered buffer too, buffered, and a device refusing the
         *  allocation leaves every step on its driver copies.
         *
         *  @par Statuses:
         *  - @c device_k The allocation never finished on @p stream.
         */
        status_t open(cuda_executor_t::stream_t const& stream, std::span<part_source_t const> sources,
                      std::size_t step_rows, std::size_t steps,
                      std::span<std::size_t const> column_row_bytes) noexcept {
            part_source_t const* registered = nullptr;
            for (part_source_t const& source : sources)
                if (!registered && source.file) registered = &source;
            if (!registered) return status_code_t::success_k;
            // Each column rounds out to whole blocks, and one more for a read's lead.
            std::size_t const block_bytes = linux_cufile_file_t::block_bytes_k;
            for (std::size_t const row_bytes : column_row_bytes)
                if (row_bytes) slot_bytes_ += round_up_to_multiple(step_rows * row_bytes + block_bytes, block_bytes);
            std::size_t const bytes = min_of<std::size_t>(steps, 2) * slot_bytes_;
            staging_ = cuda_make_unique(cuda_device_allocator_t {stream}, bytes);
            if (!staging_) return status_code_t::success_k;
            // cuFile writes from the host, so the stream's allocation must finish first.
            cuda_event_t allocated {stream.handle.api()};
            if (failed(allocated.record(stream.handle)) || failed(allocated.wait())) return status_code_t::device_k;
            cufile_api_t const& api = registered->file.api();
            if (cufile_register_staging(api, staging_.get(), bytes) == cufile_staging_t::registered_k) cufile_ = &api;
            sources_ = sources;
            return status_code_t::success_k;
        }

        /**
         *  @brief Reads @p extents into slot @p slot when they lie in a registered part, through
         *      whole blocks, and points each at its staged bytes; leaves them otherwise.
         *
         *  @par Statuses:
         *  - @c io_k A read ended short.
         */
        status_t read(std::size_t slot, std::span<bytes_view_t* const> extents) noexcept {
            part_source_t const* const holder = staging_ ? cufile_holder(sources_, *extents.front()) : nullptr;
            if (!holder) return status_code_t::success_k;
            std::size_t into = slot * slot_bytes_;
            for (bytes_view_t* const extent : extents) {
                auto const [staged, read_status] = holder->file.read(
                    static_cast<std::size_t>(extent->data() - holder->part.data()), extent->size(), staging_.get(),
                    into);
                if (failed(read_status)) return read_status;
                *extent = staged;
            }
            return status_code_t::success_k;
        }

      private:
        /** The slots back to back; empty until a registered part opened them. */
        cuda_unique_ptr<byte_t, cuda_device_allocator_t> staging_;

        /** The mapped parts the steps read from. */
        std::span<part_source_t const> sources_;

        /** The cuFile entries the staging registered with, which deregister it as it dies; null
         *  while the driver holds no registration of it. */
        cufile_api_t const* cufile_ = nullptr;

        /** Bytes one slot holds. */
        std::size_t slot_bytes_ = 0;
    };

    /** Sixteen bytes every NVIDIA kit loads at once - the host's spelling of the kernels' @c uint4,
     *  which only the CUDA SDK declares. */
    struct alignas(16) fragment_t {
        u32_t x, y, z, w;
    };

    /** Lanes of an NVIDIA warp, which the register ladder's rungs count ranks in. */
    static constexpr u32_t wave_lanes() noexcept { return 32; }

    /** Lanes cooperating on one row: the smallest power of two covering its operands, at most one
     *  per gather in flight, past which a wider row costs reductions where it could cost steps. */
    u32_t lanes_per_row(core_t const& core) const noexcept {
        return min_of(std::bit_ceil(core.code_fragments_per_row()), vram_max_gathers_in_flight_k);
    }

    /** Bytes of a walk's query span: its row's operands as the kit widens a query, in whole
     *  fragments. */
    u32_t query_span_bytes(core_t const& core) const noexcept;

    /** Whether a search, multiply or attend launch fits on this device: per warp, the query span
     *  and the @p attend_scratch_bytes an attend keeps past it, beside the static batch buffers,
     *  on each of the @p resident_blocks blocks a multiprocessor keeps resident. Defined in
     *  @c vram_nvidia_index.cuh, where the kits are visible. */
    bool walk_scratch_fits(core_t const& core, u32_t resident_blocks,
                           std::size_t attend_scratch_bytes = 0) const noexcept;

    /** Whether a builder launch fits @p scratch_bytes_per_warp of per-warp scratch in shared
     *  memory beside the batch buffers and schedule state, on every block a multiprocessor keeps
     *  resident; when it cannot, the warp's arena slice keeps it, as Apple's always does. Defined
     *  in @c vram_nvidia_index.cuh. */
    bool build_scratch_fits(core_t const& core, u32_t scratch_bytes_per_warp) const noexcept;

    /** Whether a round's gather or restitch fits @p dynamic_bytes of shared memory beside the
     *  restitch's batch buffers and schedule state, on the one block a multiprocessor keeps
     *  resident. Defined in @c vram_nvidia_index.cuh. */
    bool round_scratch_fits(core_t const& core, std::size_t dynamic_bytes) const noexcept;

    /** Shared memory a gather's block keeps: none, since its kit tiles read the hubs in place, as a
     *  scan reads its queries. */
    static constexpr std::size_t gather_shared_bytes_(std::size_t) noexcept { return 0; }

    /** Shared memory a restitch's block scores its mates in: two tiles of staged candidates per
     *  query, whatever the neighborhood's rows take, which its kit tiles read in place. */
    static constexpr std::size_t mates_shared_bytes_(std::size_t) noexcept {
        return 2 * vram_scan_tile_k * vram_scan_tile_k * gpu_scored_node_bytes<node_id_t>;
    }

    /** The bytes an executor's run must hold before a context carved over it can search or multiply
     *  @p rows rows under @p config, writing @c config.count columns per row, one aligned term per
     *  carve the verb makes; zero for a walker's slice past 32 bits, which the walk refuses. */
    std::size_t traversal_memory_usage(core_t const& core, std::size_t rows,
                                       vram_search_config_t config) const noexcept {
        static_assert(sizeof(dot_t) == sizeof(distance_t),
                      "Multiplies write dots where searches write distances, so one column width sizes both");
        if (!core.dimensions() || !core.device_.multiprocessor_count) return 0;
        auto aligned = [](std::size_t bytes) noexcept {
            return divide_round_up<std::size_t>(bytes, default_alignment_k) * default_alignment_k;
        };
        // Search widens the candidates to cover its count while multiply walks the bare factor, so
        // the wider one sizes.
        u32_t const expansion = max_of<u32_t>(gpu_walk_breadth(config.expansion_factor, config.count),
                                              core.non_zero_expansion_factor(config));
        bool const wide = expansion > vram_widest_candidate_slots_k * 32;
        u32_t const candidate_slots = core.candidate_slots_for_(expansion);
        gpu_arena_shape_t const arena_shape = core.arena_shape_for(
            core.walk_selection_nodes_(expansion, candidate_slots),
            wide ? frontier_kind_t::wide_arena_k : frontier_kind_t::register_ladder_k);
        // A scan walks no arena, and keeps its matches past the outputs on a fragment boundary; the
        // walks keep as many blocks resident as a search on the same rung, an attend no more.
        bool const scans = config.traversal == traversal_t::scan_k;
        if (!scans && arena_shape.slice_bytes<node_id_t>() == (std::numeric_limits<u32_t>::max)()) return 0;
        u32_t const resident_blocks = resident_blocks_(vram_kernel_t::search_k, wide ? 0 : candidate_slots);
        std::size_t const arena_warps =
            scans ? 0 : std::size_t {core.walk_blocks_(rows, resident_blocks)} * vram_warps_per_block_k;
        std::size_t scan_bytes = 0;
        if (scans) {
            auto const [scratch, status] = scan_scratch_bytes_(core, rows, config.count, core_t::max_node_count_k);
            if (failed(status)) return 0;
            scan_bytes = core_t::fragment_bytes_k + scratch;
        }
        std::size_t const staging_bytes = rows * core.row_bytes() + core.import_bytes_(rows, nk_f64_k) +
                                          rows * config.count * (sizeof(node_id_t) + sizeof(distance_t)) +
                                          rows * sizeof(u32_t) + scan_bytes;
        return aligned(sizeof(vram_telemetry_block_t)) + 2 * aligned(sizeof(u32_t)) +
               aligned(arena_warps * arena_shape.slice_bytes<node_id_t>()) + aligned(staging_bytes);
    }

#pragma region Search

    /** What every walking verb stages ahead of its sink: the queries, the walk's breadth and
     *  arena, the frontier the walks keep, the staging past the uploads, and any heads the walks
     *  rescore by - which the kernel side turns into its search view and rescoring. */
    struct walk_launch_t {

        /** The staged query rows, @ref queries_stride fragments apart, device-resident. */
        fragment_t const* queries = nullptr;
        u32_t queries_count = 0;
        u32_t queries_stride = 0;

        /** The watermark snapshotted at staging: landmarks are drawn below it and no neighbor at or
         *  past it is followed. */
        u32_t visible = 0;

        /** Bytes of the per-warp dynamic-shared slice: the query span, and an attend's fold past
         *  it. */
        u32_t scratch_bytes_per_warp = 0;

        /** Requested expansion; past the register ladder it is the wide walk's budget. */
        u32_t expansion = 0;

        /** The traversal arena every warp carves its slice from, and the slice's shape. */
        byte_t* arena = nullptr;
        gpu_arena_shape_t arena_shape {};

        /** The context's epoch floor at launch. */
        u32_t epoch_base = 0;

        /** The register ladder's width, when the ladder serves. */
        u32_t candidate_slots = 0;

        /** Walks the device runs at once on the walk's rung, and the rows whose neighbors fill a
         *  walk's candidates: the two shares @ref walk_width splits. */
        u32_t concurrent_walks = 0;
        u32_t filling_nodes = 0;

        /** Which frontier the walks keep. */
        frontier_kind_t frontier = frontier_kind_t::register_ladder_k;

        /** The staging bytes past the queries and any heads, where the sink writes its outputs. */
        byte_t* outputs = nullptr;

        /** The heads staged beside the queries, their weights under an indexer, and the heads per
         *  query - null and zero for a plain walk. */
        fragment_t const* heads = nullptr;
        f32_t const* weights = nullptr;
        u32_t heads_count = 0;
    };

    /** Validates and uploads @p queries, then any indexer or attend @p heads and the indexer's
     *  weights, sizes the arena for @p expansion unless the @p traversal scans, and reserves
     *  @p outputs_bytes of staging past them: everything a walking or scanning verb stages before
     *  its sink, bound below the @p visible rows. Until the context drains, the queries, the heads
     *  and the context stay live. */
    template <typename heads_type_>
    expected<walk_launch_t> stage_walk_(core_t& core, kernel_table_t const& kernels, rows_view_t queries,
                                        [[maybe_unused]] heads_type_ const& heads, traversal_context_t& context,
                                        traversal_t traversal, u32_t expansion, std::size_t outputs_bytes,
                                        std::size_t visible) noexcept {
        constexpr bool indexer_k = std::is_same_v<heads_type_, indexer_heads<scalar_t>>;
        constexpr bool attend_k = std::is_same_v<heads_type_, attend_heads_t>;
        // An attend walks one token per run of its heads' rows, navigating by the first of them.
        std::size_t queries_count = queries.rows, queries_stride = core.fragments_per_row();
        if constexpr (attend_k) queries_count /= heads.heads_count, queries_stride *= heads.heads_count;
        if (context.device() != core.device_.ordinal || !context) return {{}, status_code_t::config_mismatch_k};
        if (queries_stride > (std::numeric_limits<u32_t>::max)()) return {{}, status_code_t::overflow_k};
        // Validated with the rest: past here a refusal would already have burned epoch space.
        if (status_t const refusal = core.rows_refusal_(queries); failed(refusal)) return {{}, refusal};
        std::size_t heads_rows = 0;
        if constexpr (indexer_k) {
            heads_rows = heads.heads.extent(0);
            if (heads.weights.extent(0) != queries_count || heads_rows != queries_count * heads.weights.extent(1))
                return {{}, status_code_t::config_mismatch_k};
            if (status_t const refusal = core.rows_refusal_(heads.heads); failed(refusal)) return {{}, refusal};
        }
        if constexpr (attend_k) heads_rows = queries.rows;
        cuda_stream_handle_t const stream = context.stream();

        // Past the register ladder's widest rung the arena-backed walk serves.
        frontier_kind_t const frontier = expansion > vram_widest_candidate_slots_k * 32
                                             ? frontier_kind_t::wide_arena_k
                                             : frontier_kind_t::register_ladder_k;
        u32_t const candidate_slots = core.candidate_slots_for_(expansion);
        gpu_arena_shape_t const arena_shape = core.arena_shape_for(
            core.walk_selection_nodes_(expansion, candidate_slots), frontier);
        // A scan walks nothing, so it neither sizes nor zeroes an arena; a search, an indexed
        // search and a multiply keep as many blocks resident on one rung.
        bool const walks = traversal == traversal_t::walk_k;
        if (walks && arena_shape.slice_bytes<node_id_t>() == (std::numeric_limits<u32_t>::max)())
            return {{}, status_code_t::overflow_k};
        u32_t const rung_slots = frontier == frontier_kind_t::wide_arena_k ? 0 : candidate_slots;
        u32_t const resident_blocks = attend_k ? resident_blocks_(vram_dense_kernel_t::attend_k, rung_slots)
                                               : resident_blocks_(vram_kernel_t::search_k, rung_slots);
        u32_t const concurrent_walks = core.device_.multiprocessor_count * resident_blocks * vram_warps_per_block_k;
        u32_t const filling = filling_nodes<u32_t>(expansion, static_cast<u32_t>(core.connectivity()));
        std::size_t const arena_warps = std::size_t {core.walk_blocks_(queries_count, resident_blocks)} *
                                        vram_warps_per_block_k;
        if (walks && failed(context.reserve_arena(arena_warps * arena_shape.slice_bytes<node_id_t>())))
            return {{}, status_code_t::out_of_memory_k};
        byte_t* const arena = walks ? context.arena_.get() : nullptr;
        // The staging holds the query rows and any head rows first, since they need the widest
        // alignment, then the window importing them, the heads' weights, then the outputs; stream
        // order serializes its reuse across calls. An attend's walks navigate by each token's first
        // head where it sits among the heads.
        std::size_t const queries_bytes = attend_k ? 0 : queries_count * core.row_bytes();
        std::size_t const rows_bytes = queries_bytes + heads_rows * core.row_bytes();
        std::size_t const import_bytes = core.import_bytes_(attend_k ? heads_rows : queries_count, queries.dtype);
        std::size_t const weights_bytes = indexer_k ? heads_rows * sizeof(f32_t) : 0;
        if (failed(context.reserve_staging(rows_bytes + import_bytes + weights_bytes + outputs_bytes)))
            return {{}, status_code_t::out_of_memory_k};
        byte_t* const staging = context.staging_.get();
        byte_t* const window = staging + rows_bytes;
        u32_t epoch_base = 0;
        if (walks) {
            auto const [first_epoch, epochs_status] = context.take_epochs(
                queries_count, arena_shape.slice_bytes<node_id_t>(), arena_shape.visited_bytes<node_id_t>());
            if (failed(epochs_status)) return {{}, epochs_status};
            epoch_base = first_epoch;
        }
        // The counters zero ahead of the imports, so a cast kernel importing the queries leads
        // straight into the walk, which may then overlap its drain.
        if (cuda_fill_async(core.api(), context.telemetry_.get(), 0, sizeof(vram_telemetry_block_t), stream) !=
                cuda_success_k ||
            cuda_fill_async(core.api(), context.assigned_nodes_.get(), 0, sizeof(u32_t), stream) != cuda_success_k)
            return {{}, status_code_t::device_k};
        // Pitched uploads: device rows pad to whole fragments, and the pad bytes must be zero for
        // the zero-tail distance identity to hold.
        if ((import_bytes || core.packed_row_bytes() != core.row_bytes()) &&
            cuda_fill_async(core.api(), staging, 0, rows_bytes + import_bytes, stream) != cuda_success_k)
            return {{}, status_code_t::device_k};
        if constexpr (!attend_k)
            if (status_t const imported = core.import_rows_(kernels, staging, queries, window, stream);
                failed(imported))
                return {{}, imported};

        walk_launch_t walk;
        walk.queries = reinterpret_cast<fragment_t const*>(staging);
        walk.queries_count = static_cast<u32_t>(queries_count);
        walk.queries_stride = static_cast<u32_t>(queries_stride);
        walk.visible = static_cast<u32_t>(visible);
        walk.scratch_bytes_per_warp = query_span_bytes(core);
        walk.expansion = expansion;
        walk.arena = arena;
        walk.arena_shape = arena_shape;
        walk.epoch_base = epoch_base;
        walk.candidate_slots = candidate_slots;
        walk.concurrent_walks = concurrent_walks;
        walk.filling_nodes = filling;
        walk.frontier = frontier;
        walk.outputs = staging + rows_bytes + import_bytes + weights_bytes;
        if constexpr (indexer_k) {
            byte_t* const staged_heads = staging + queries_bytes;
            byte_t* const staged_weights = staging + rows_bytes + import_bytes;
            std::size_t const weights_row_bytes = heads.weights.extent(1) * sizeof(f32_t);
            if (failed(core.import_rows_(kernels, staged_heads, heads.heads, window, stream)) ||
                cuda_copy_2d_async(core.api(), staged_weights, weights_row_bytes, heads.weights.byte_data(),
                                   heads.weights.stride_bytes(0), weights_row_bytes, queries_count,
                                   stream) != cuda_success_k)
                return {{}, status_code_t::device_k};
            walk.heads = reinterpret_cast<fragment_t const*>(staged_heads);
            walk.weights = reinterpret_cast<f32_t const*>(staged_weights);
            walk.heads_count = static_cast<u32_t>(heads.weights.extent(1));
        }
        if constexpr (attend_k) {
            byte_t* const staged_heads = staging + queries_bytes;
            if (status_t const imported = core.import_rows_(kernels, staged_heads, heads.rows, window, stream);
                failed(imported))
                return {{}, imported};
            walk.heads = reinterpret_cast<fragment_t const*>(staged_heads);
            walk.heads_count = static_cast<u32_t>(heads.heads_count);
        }
        return {walk, status_code_t::success_k};
    }

    /** The submission half of @c search: stages the queries and @p heads, launches walks over the
     *  @p visible rows, or a scan of them past its outputs, and queues the pitched writeback. Until
     *  the context drains, the queries, the heads, both outputs and the context stay live; across
     *  contexts they must not share a buffer at all. */
    template <typename heads_type_ = dummy_heads_t>
    expected<search_result_t> submit_search_(core_t& core, rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                             nk::matrix_span<distance_t> distances, std::span<u32_t> counts,
                                             traversal_context_t& context, vram_search_config_t config,
                                             std::size_t visible, heads_type_ const& heads = {}) noexcept {
        std::size_t const queries_count = queries.rows;
        bool const scans = config.traversal == traversal_t::scan_k;
        bool const wants_distances = distances.extent(0) != 0;
        if (node_ids.extent(0) != queries_count || node_ids.extent(1) < config.count ||
            (wants_distances && (distances.extent(0) != queries_count || distances.extent(1) < config.count)) ||
            (!counts.empty() && counts.size() != queries_count) || queries.columns != core.dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (node_ids.stride_bytes(0) < static_cast<std::ptrdiff_t>(config.count * sizeof(node_id_t)) ||
            (wants_distances &&
             distances.stride_bytes(0) < static_cast<std::ptrdiff_t>(config.count * sizeof(distance_t))) ||
            (queries.stride && queries.stride < packed_bytes(queries.dtype, queries.columns)))
            return {{}, status_code_t::unsupported_layout_k};
        // Indexer heads rescore the batches a walk gathers, and a scan gathers none.
        if (scans && !std::is_same_v<heads_type_, dummy_heads_t>) return {{}, status_code_t::unsupported_k};
        if (!queries_count) return {{}, status_code_t::success_k};
        // An index that never grew holds no row, so every query finds none.
        if (!core.vectors_matrix_.reserved_bytes()) {
            if (!context || context.device() != core.device_.ordinal) return {{}, status_code_t::config_mismatch_k};
            if (status_t const refusal = core.rows_refusal_(queries); failed(refusal)) return {{}, refusal};
            return {{}, core.answer_never_grown_(node_ids, counts, config.count, context)};
        }
        // A never-grown index answers first, as the device a scan plans on may be unset.
        std::size_t scan_bytes = 0;
        if (scans) {
            auto const [scratch, status] = scan_scratch_bytes_(core, queries_count, config.count, visible);
            if (failed(status)) return {{}, status};
            scan_bytes = scratch;
        }

        // The expansion covers the count, so the ladder's candidates hold every rank, and past it
        // the arena frontier ranks everything it saw.
        u32_t const expansion = gpu_walk_breadth(config.expansion_factor, config.count);
        std::size_t const results_count = queries_count * config.count;
        std::size_t const ids_bytes = results_count * sizeof(node_id_t);
        std::size_t const distances_bytes = wants_distances ? results_count * sizeof(distance_t) : 0;
        std::size_t const counts_bytes = counts.empty() ? 0 : queries_count * sizeof(u32_t);
        // A scan's matches follow the outputs on the next fragment boundary.
        std::size_t const scratch_offset = round_up_to_multiple<std::size_t>(ids_bytes + distances_bytes + counts_bytes,
                                                                             sizeof(fragment_t));
        std::size_t const outputs_bytes = scans ? scratch_offset + scan_bytes
                                                : ids_bytes + distances_bytes + counts_bytes;
        auto const [kernels, kernels_status] = kernel_table_of(context);
        if (failed(kernels_status)) return {{}, kernels_status};
        auto const staged = stage_walk_(core, *kernels, queries, heads, context, config.traversal, expansion,
                                        outputs_bytes, visible);
        if (!staged) return {{}, staged.status};
        node_id_t* const device_ids = reinterpret_cast<node_id_t*>(staged.value.outputs);
        distance_t* const device_distances = wants_distances
                                                 ? advance_bytes<distance_t>(staged.value.outputs, ids_bytes)
                                                 : nullptr;
        u32_t* const device_counts = counts.empty()
                                         ? nullptr
                                         : advance_bytes<u32_t>(staged.value.outputs, ids_bytes + distances_bytes);
        cuda_stream_handle_t const stream = context.stream();
        status_t const launched = scans ? launch_scan_(core, *kernels, staged.value,
                                                       staged.value.outputs + scratch_offset, device_ids,
                                                       device_distances, device_counts, config.count, context)
                                        : launch_search_(core, *kernels, staged.value, device_ids, device_distances,
                                                         device_counts, config.count, context);
        if (failed(launched)) return {{}, launched};
        // The outputs may be wider than the count, so a sharded index can hand every shard its own
        // columns of one results matrix.
        if (cuda_copy_2d_async(core.api(), node_ids.data(), node_ids.stride_bytes(0), device_ids,
                               config.count * sizeof(node_id_t), config.count * sizeof(node_id_t), queries_count,
                               stream) != cuda_success_k)
            return {{}, status_code_t::device_k};
        if (wants_distances &&
            cuda_copy_2d_async(core.api(), distances.data(), distances.stride_bytes(0), device_distances,
                               config.count * sizeof(distance_t), config.count * sizeof(distance_t), queries_count,
                               stream) != cuda_success_k)
            return {{}, status_code_t::device_k};
        if (device_counts &&
            cuda_copy_async(core.api(), counts.data(), device_counts, counts_bytes, stream) != cuda_success_k)
            return {{}, status_code_t::device_k};
        return {{}, status_code_t::success_k};
    }

    /** The submission half of @c multiply: stages the rows, launches walks over the @p visible
     *  rows, and queues the writeback of the kept pairs and the scored counts. */
    expected<search_result_t> submit_multiply_(core_t& core, rows_view_t left, nk::matrix_span<node_id_t> node_ids,
                                               nk::matrix_span<dot_output_t> products, std::span<u32_t> counts,
                                               traversal_context_t& context, vram_search_config_t config,
                                               std::size_t visible) noexcept {
        std::size_t const rows_count = left.rows;
        std::size_t const wanted = node_ids.extent(1);
        if (node_ids.extent(0) != rows_count || products.extent(0) != rows_count || products.extent(1) != wanted ||
            counts.size() != rows_count || left.columns != core.dimensions())
            return {{}, status_code_t::config_mismatch_k};
        if (rows_count && (node_ids.stride_bytes(0) < static_cast<std::ptrdiff_t>(wanted * sizeof(node_id_t)) ||
                           products.stride_bytes(0) < static_cast<std::ptrdiff_t>(wanted * sizeof(dot_output_t)) ||
                           (left.stride && left.stride < packed_bytes(left.dtype, left.columns))))
            return {{}, status_code_t::unsupported_layout_k};
        if (config.traversal != traversal_t::walk_k) return {{}, status_code_t::unsupported_k};
        if (!rows_count) return {{}, status_code_t::success_k};
        if (!core.vectors_matrix_.reserved_bytes()) {
            if (!context || context.device() != core.device_.ordinal) return {{}, status_code_t::config_mismatch_k};
            if (status_t const refusal = core.rows_refusal_(left); failed(refusal)) return {{}, refusal};
            return {{}, core.answer_never_grown_(node_ids, counts, wanted, context)};
        }
        std::size_t const ids_bytes = rows_count * wanted * sizeof(node_id_t);
        std::size_t const products_bytes = rows_count * wanted * sizeof(dot_t);
        auto const [kernels, kernels_status] = kernel_table_of(context);
        if (failed(kernels_status)) return {{}, kernels_status};
        auto const staged = stage_walk_(core, *kernels, left, dummy_heads_t {}, context, config.traversal,
                                        core.non_zero_expansion_factor(config),
                                        ids_bytes + products_bytes + rows_count * sizeof(u32_t), visible);
        if (!staged) return {{}, staged.status};
        node_id_t* const device_ids = reinterpret_cast<node_id_t*>(staged.value.outputs);
        dot_t* const device_products = advance_bytes<dot_t>(staged.value.outputs, ids_bytes);
        u32_t* const device_counts = advance_bytes<u32_t>(staged.value.outputs, ids_bytes + products_bytes);
        cuda_stream_handle_t const stream = context.stream();
        if (status_t const launched = launch_multiply_(core, *kernels, staged.value, device_ids, device_products,
                                                       device_counts, static_cast<u32_t>(wanted), context);
            failed(launched))
            return {{}, launched};
        if (wanted &&
            (cuda_copy_2d_async(core.api(), node_ids.data(), node_ids.stride_bytes(0), device_ids,
                                wanted * sizeof(node_id_t), wanted * sizeof(node_id_t), rows_count,
                                stream) != cuda_success_k ||
             cuda_copy_2d_async(core.api(), products.data(), products.stride_bytes(0), device_products,
                                wanted * sizeof(dot_t), wanted * sizeof(dot_t), rows_count, stream) != cuda_success_k))
            return {{}, status_code_t::device_k};
        if (cuda_copy_async(core.api(), counts.data(), device_counts, rows_count * sizeof(u32_t), stream) !=
            cuda_success_k)
            return {{}, status_code_t::device_k};
        return {{}, status_code_t::success_k};
    }

    /** The submission half of @c attend: stages every token's @p heads once, each walk navigating
     *  by its token's first, widens each warp's scratch by @p attend_scratch_bytes, and launches
     *  the attend kernel of @p kernels over @p sink_type_ on the @p visible rows. Until the
     *  context drains, the heads and the context stay live. */
    template <typename sink_type_>
    status_t submit_attend_(core_t& core, kernel_table_t const& kernels, attend_heads_t heads,
                            u32_t attend_scratch_bytes, vram_arguments_t& arguments, traversal_context_t& context,
                            vram_search_config_t config, std::size_t visible) noexcept {
        auto staged = stage_walk_(core, kernels, heads.rows, heads, context, config.traversal,
                                  core.non_zero_expansion_factor(config), 0, visible);
        if (!staged) return staged.status;
        walk_launch_t& walk = staged.value;
        walk.scratch_bytes_per_warp += attend_scratch_bytes;
        arguments.search = search_view_(core, walk, context);
        arguments.rescoring = {reinterpret_cast<byte_t const*>(walk.heads), nullptr, walk.heads_count};
        vram_kernel_symbol_t symbol;
        vram_kernel_symbol(symbol, "dense", "cuda_dense_kernel", "cuda_arguments_t", vram_dense_kernel_t::attend_k,
                           capability_k, vector_dtype_, walk_slots_(walk), itanium_type<sink_type_> {});
        return launch_walk_(core, kernels, vram_dense_kernel_t::attend_k, kernels.module.function(symbol.text), walk,
                            arguments, context);
    }

#pragma endregion Search

#pragma region Launches

    /** Blocks of @p kernel on its @p slots rung resident per multiprocessor, as its launch bounds
     *  read them; every grid and the arena behind it are sized by it. */
    static constexpr u32_t resident_blocks_(vram_kernel_t kernel, u32_t slots) noexcept {
        return cuda_resident_blocks<capability_k, vector_dtype_>(kernel, slots);
    }
    static constexpr u32_t resident_blocks_(vram_dense_kernel_t kernel, u32_t slots) noexcept {
        return cuda_resident_blocks<capability_k, vector_dtype_>(kernel, slots);
    }

    /** Blocks of a scan's persistent grid, as many per multiprocessor as its shared memory holds
     *  scanning blocks. */
    static u32_t scan_grid_(core_t const& core) noexcept {
        return vram_scan_grid(core.device_.multiprocessor_count, core.device_.cache_bytes_per_core());
    }

    /** Row ranges a scan of @p queries queries over @p visible rows splits into on its grid. */
    static u32_t scan_ranges_(core_t const& core, std::size_t queries, std::size_t visible) noexcept {
        if (!std::in_range<u32_t>(queries) || !std::in_range<u32_t>(visible)) return 0;
        return vram_scan_ranges(scan_grid_(core), divide_round_up<u32_t>(static_cast<u32_t>(queries), vram_scan_tile_k),
                                static_cast<u32_t>(visible));
    }

    /** Bytes of a scan's scratch over @p queries queries keeping @p count matches apiece among
     *  @p visible rows, in every range @ref scan_ranges_ splits the rows into. */
    static expected<std::size_t> scan_scratch_bytes_(core_t const& core, std::size_t queries, std::size_t count,
                                                     std::size_t visible) noexcept {
        constexpr std::size_t counters_k = round_up_to_multiple(sizeof(vram_telemetry_block_t), default_alignment_k) +
                                           2 * round_up_to_multiple(sizeof(u32_t), default_alignment_k);
        std::size_t const reserved_bytes = counters_k + default_alignment_k - 1 + core_t::fragment_bytes_k +
                                           core.import_bytes_(queries, nk_f64_k);
        return vram_scan_scratch_bytes(queries, scan_ranges_(core, queries, visible), count, core.row_bytes(),
                                       reserved_bytes);
    }

    /** Threads per block, one warp's worth per resident warp. */
    inline static constexpr u32_t block_threads_k = vram_warps_per_block_k * 32;

    /** The loaded @p kernel on its @p slots rung in @p kernels. */
    static cuda_function_handle_t kernel_function_(kernel_table_t const& kernels, vram_kernel_t kernel,
                                                   u32_t slots) noexcept {
        return kernels.functions[cuda_dense_kernel_speller_t::index(kernel, slots)];
    }
    static cuda_function_handle_t kernel_function_(kernel_table_t const& kernels, vram_dense_kernel_t kernel,
                                                   u32_t slots) noexcept {
        return kernels.functions[cuda_dense_kernel_speller_t::index(kernel, slots)];
    }

    /** Launches @p function of @p kernels over @p blocks of the standard warp complement on
     *  @p stream, raising its dynamic-shared ceiling first when @p shared_bytes outgrow the default
     *  window, with @p rows_map beside @p arguments for a walk to gather its rows through. */
    static status_t launch_(kernel_table_t const& kernels, cuda_function_handle_t function, u32_t blocks,
                            u32_t shared_bytes, cuda_stream_handle_t stream, vram_arguments_t const& arguments,
                            cuda_rows_map_t const& rows_map = {}) noexcept {
        return cuda_launch(
            kernels.module.api(), function, blocks, block_threads_k, shared_bytes, stream,
            cuda_overlaps_launches(capability_k) ? cuda_overlap_t::overlapping_k : cuda_overlap_t::serialized_k,
            cuda_arguments_t {arguments, rows_map});
    }

    /** Launches the loaded @p kernel of @p kernels on its @p slots rung, as the core's own launches
     *  name it. */
    static status_t launch_(kernel_table_t const& kernels, vram_kernel_t kernel, u32_t slots, u32_t blocks,
                            u32_t shared_bytes, cuda_stream_handle_t stream,
                            vram_arguments_t const& arguments) noexcept {
        return launch_(kernels, kernel_function_(kernels, kernel, slots), blocks, shared_bytes, stream, arguments);
    }
    static status_t launch_(kernel_table_t const& kernels, vram_dense_kernel_t kernel, u32_t slots, u32_t blocks,
                            u32_t shared_bytes, cuda_stream_handle_t stream,
                            vram_arguments_t const& arguments) noexcept {
        return launch_(kernels, kernel_function_(kernels, kernel, slots), blocks, shared_bytes, stream, arguments);
    }

    /** The vectors matrix as the tensor map the walks gather rows through, spanning the ceiling the
     *  first growth bound, so the storage grows under it: encoded by the first walk launch and
     *  kept, while launches racing it use their own. Zeroed where the schedule gathers no rows or
     *  the driver cannot encode the map. Defined in @c vram_nvidia_index.cuh. */
    cuda_rows_map_t rows_map_(core_t& core) noexcept;

    /** Launches the rows of @p build in waves, each queued behind the last and as wide as the IDs
     *  below it, never narrower than @c vram_admission_ramp_floor_k, so every ID a wave admits
     *  walks rows already published, and each followed by the back-link launch that links its
     *  appended nodes from the nodes they picked. A wave failing after an earlier one launched
     *  keeps the failure, since those rows cannot be un-claimed. */
    status_t launch_insert_(core_t& core, vram_build_t const& build, u32_t candidate_slots,
                            traversal_context_t& context) noexcept {
        auto const [kernels, kernels_status] = kernel_table_of(context);
        if (failed(kernels_status)) return kernels_status;
        vram_arguments_t arguments {};
        cuda_stream_handle_t const stream = context.stream();
        cuda_function_handle_t const insert = kernel_function_(*kernels, vram_kernel_t::insert_k, candidate_slots);
        cuda_function_handle_t const back_link = kernel_function_(*kernels, vram_kernel_t::back_link_k, 0);
        // Both launches carve their warps' slices from the one arena, sized for the insert's grid,
        // which the back-link's resident count matches.
        static_assert(
            resident_blocks_(vram_kernel_t::back_link_k, 0) == resident_blocks_(vram_kernel_t::insert_k, 0),
            "Both launches carve their warps' slices from the insert's arena, so the back-link keeps its residency");
        u32_t const blocks = core.device_.multiprocessor_count *
                             resident_blocks_(vram_kernel_t::insert_k, candidate_slots);
        u32_t const back_link_rows = core.reselection_nodes_();
        u32_t const back_link_scratch = build.arena_shape.scratch_bytes
                                            ? 0u
                                            : core.build_scratch_bytes_per_warp(back_link_rows);
        cuda_rows_map_t const rows_map = rows_map_(core);
        auto zeroed = [&](u32_t* counters, u32_t count) noexcept {
            return cuda_fill_async(core.api(), counters, 0, count * sizeof(u32_t), stream) == cuda_success_k;
        };
        // Overlapping launches claim from three counters a wave, the insert's, the back-link's and
        // the touched count, which one fill zeroes ahead of the waves they serve, so no fill sits
        // between two launches and keeps the later one from overlapping the earlier one's drain.
        constexpr bool chained_k = cuda_overlaps_launches(capability_k);
        constexpr u32_t chained_waves_k = cuda_claim_counters_k / 3;
        for (u32_t wave_first = build.first_id, wave = 0; wave_first != build.end_id; ++wave) {
            u32_t const wave_end = static_cast<u32_t>(
                vram_admission_wave_end(wave_first, build.end_id, vram_dense_admission_share_log2_k));
            u32_t const offset = wave_first - build.first_id;
            u32_t const slot = wave % chained_waves_k;
            u32_t* const counters = build.assigned_nodes + (chained_k ? 3 * slot : 0);
            arguments.build = build;
            arguments.build.staging = build.staging + std::size_t {offset} * core.row_bytes();
            arguments.build.first_id = wave_first;
            arguments.build.end_id = wave_end;
            arguments.build.epoch_base = build.epoch_base + offset;
            arguments.build.assigned_nodes = counters;
            if constexpr (chained_k) arguments.build.touched_count = counters + 2;
            bool const counters_zeroed = chained_k ? slot != 0 || zeroed(build.assigned_nodes, cuda_claim_counters_k)
                                                   : zeroed(build.assigned_nodes, 1) && zeroed(build.touched_count, 1);
            status_t launched = counters_zeroed ? status_code_t::success_k : status_code_t::device_k;
            if (succeeded(launched))
                launched = launch_(*kernels, insert, blocks, vram_warps_per_block_k * build.scratch_bytes_per_warp,
                                   stream, arguments, rows_map);
            if (failed(launched)) return offset ? core.fail_(launched) : launched;
            // The wave's rows are queued now, so a failure past here can no longer be un-claimed.
            arguments.build.scratch_bytes_per_warp = back_link_scratch;
            arguments.build.selection_nodes = back_link_rows;
            if constexpr (chained_k) arguments.build.assigned_nodes = counters + 1;
            else if (!zeroed(build.assigned_nodes, 1)) return core.fail_(status_code_t::device_k);
            if (status_t const linked = launch_(*kernels, back_link, blocks, vram_warps_per_block_k * back_link_scratch,
                                                stream, arguments);
                failed(linked))
                return core.fail_(linked);
            wave_first = wave_end;
        }
        return status_code_t::success_k;
    }

    /** Queues one phase of @p fold over the rows of its launching shard on @p context 's stream,
     *  each warp's re-selection scratch in shared memory when it fits there and in the context's
     *  arena otherwise; the caller fills everything but the scratch, the counters and the
     *  telemetry, which zero ahead of the launch. */
    status_t launch_fold_(core_t const& core, vram_fold_t fold, traversal_context_t& context) const noexcept {
        static_assert(resident_blocks_(vram_dense_kernel_t::fold_k, 0) <= resident_blocks_(vram_kernel_t::refine_k, 0),
                      "A fold keeps no more blocks resident than the builders its scratch is checked against");
        auto const [kernels, kernels_status] = kernel_table_of(context);
        if (failed(kernels_status)) return kernels_status;
        u32_t const scratch_bytes = core.build_scratch_bytes_per_warp(fold.selection_nodes);
        bool const shared = build_scratch_fits(core, scratch_bytes);
        u32_t const blocks = core.device_.multiprocessor_count * resident_blocks_(vram_dense_kernel_t::fold_k, 0);
        fold.arena_shape = gpu_arena_shape(0, 0, shared ? 0u : scratch_bytes);
        if (fold.arena_shape.slice_bytes<node_id_t>() == (std::numeric_limits<u32_t>::max)())
            return status_code_t::overflow_k;
        fold.scratch_bytes_per_warp = shared ? scratch_bytes : 0u;
        if (failed(context.reserve_arena_scratch(std::size_t {blocks} * vram_warps_per_block_k *
                                                 fold.arena_shape.slice_bytes<node_id_t>())))
            return status_code_t::out_of_memory_k;
        fold.arena = context.arena_.get();
        fold.telemetry = context.telemetry_.get();
        fold.assigned_nodes = context.assigned_nodes_.get();
        if (cuda_fill_async(core.api(), fold.telemetry, 0, sizeof(vram_telemetry_block_t), context.stream()) !=
                cuda_success_k ||
            cuda_fill_async(core.api(), fold.assigned_nodes, 0, sizeof(u32_t), context.stream()) != cuda_success_k)
            return status_code_t::device_k;
        vram_arguments_t arguments {};
        arguments.fold = fold;
        return launch_(*kernels, kernel_function_(*kernels, vram_dense_kernel_t::fold_k, 0), blocks,
                       vram_warps_per_block_k * fold.scratch_bytes_per_warp, context.stream(), arguments);
    }

    /** The search view every walking verb launches over. */
    vram_search_t search_view_(core_t const& core, walk_launch_t const& walk,
                               traversal_context_t& context) const noexcept {
        return {core.storage(),
                reinterpret_cast<byte_t const*>(walk.queries),
                walk.queries_count,
                walk.queries_stride,
                walk.visible,
                walk.scratch_bytes_per_warp,
                query_span_bytes(core),
                walk.expansion,
                walk.arena,
                walk.arena_shape,
                walk.epoch_base,
                context.telemetry_.get(),
                context.assigned_nodes_.get(),
                walk.concurrent_walks,
                walk.filling_nodes};
    }

    /** The rung a walk runs on: its register ladder's width, or zero for the arena frontier. */
    static u32_t walk_slots_(walk_launch_t const& walk) noexcept {
        return walk.frontier == frontier_kind_t::wide_arena_k ? 0 : walk.candidate_slots;
    }

    /** Launches one walk per query of @p walk through @p function, the @p kernel on the walk's
     *  rung, over @p arguments, and reports the launch's own verdict. */
    template <typename kernel_enum_type_>
    status_t launch_walk_(core_t& core, kernel_table_t const& kernels, kernel_enum_type_ kernel,
                          cuda_function_handle_t function, walk_launch_t const& walk, vram_arguments_t const& arguments,
                          traversal_context_t& context) noexcept {
        return launch_(
            kernels, function, core.walk_blocks_(walk.queries_count, resident_blocks_(kernel, walk_slots_(walk))),
            vram_warps_per_block_k * walk.scratch_bytes_per_warp, context.stream(), arguments, rows_map_(core));
    }

    /** Walks every query of @p walk, writing its nearest @p count IDs and, unless null, their
     *  distances and how many it found; staged indexer weights pick the indexer-rescored walk. */
    status_t launch_search_(core_t& core, kernel_table_t const& kernels, walk_launch_t const& walk, node_id_t* ids,
                            distance_t* distances, u32_t* counts, u32_t count, traversal_context_t& context) noexcept {
        vram_arguments_t arguments {};
        arguments.search = search_view_(core, walk, context);
        arguments.search_sink = {ids, distances, counts, count, core.kernel_};
        // Only the floating dtypes take indexer heads, so only they rescore.
        if constexpr (a_floating_scalar<scalar_t>)
            if (walk.weights) {
                arguments.rescoring = {reinterpret_cast<byte_t const*>(walk.heads), walk.weights, walk.heads_count};
                vram_dense_kernel_t const kernel = vram_dense_kernel_t::search_indexer_k;
                return launch_walk_(core, kernels, kernel, kernel_function_(kernels, kernel, walk_slots_(walk)), walk,
                                    arguments, context);
            }
        vram_kernel_t const kernel = vram_kernel_t::search_k;
        return launch_walk_(core, kernels, kernel, kernel_function_(kernels, kernel, walk_slots_(walk)), walk,
                            arguments, context);
    }

    /** Scans every query of @p walk against every visible row on a persistent grid, claiming the
     *  work items @ref scan_ranges_ splits it into and keeping their matches in @p scratch, then
     *  merges each query's ranges into its nearest @p count IDs and, unless null, their distances
     *  and how many it found. */
    status_t launch_scan_(core_t& core, kernel_table_t const& kernels, walk_launch_t const& walk, byte_t* scratch,
                          node_id_t* ids, distance_t* distances, u32_t* counts, u32_t count,
                          traversal_context_t& context) noexcept {
        vram_arguments_t arguments {};
        arguments.search = search_view_(core, walk, context);
        arguments.search.arena = scratch;
        arguments.search.scan_ranges = scan_ranges_(core, walk.queries_count, walk.visible);
        arguments.search_sink = {ids, distances, counts, count, core.kernel_};
        if (status_t const scanned = launch_(kernels, vram_dense_kernel_t::scan_k, 0, scan_grid_(core), 0,
                                             context.stream(), arguments);
            failed(scanned))
            return scanned;
        return launch_(kernels, vram_dense_kernel_t::merge_ranges_k, 0,
                       divide_round_up<u32_t>(walk.queries_count, vram_warps_per_block_k), 0, context.stream(),
                       arguments);
    }

    /** Walks every row of @p walk, writing up to @p wanted kept pairs per row and the pairs each
     *  scored. */
    status_t launch_multiply_(core_t& core, kernel_table_t const& kernels, walk_launch_t const& walk, node_id_t* ids,
                              dot_t* products, u32_t* counts, u32_t wanted, traversal_context_t& context) noexcept {
        vram_arguments_t arguments {};
        arguments.search = search_view_(core, walk, context);
        arguments.multiply_sink = {ids, reinterpret_cast<byte_t*>(products), counts, wanted};
        return launch_walk_(core, kernels, vram_dense_kernel_t::multiply_k,
                            kernel_function_(kernels, vram_dense_kernel_t::multiply_k, walk_slots_(walk)), walk,
                            arguments, context);
    }

#pragma endregion Launches

  private:

    /** The map @ref rows_map_ keeps once published. */
    cuda_rows_map_t rows_map_kept_ {};

    /** Zero until a launch claims the map's encoding, one while it writes @c rows_map_kept_, and
     *  two once published, read and written through atomic references. */
    u32_t rows_map_state_ = 0;
};

/**
 *  @brief Vector Search index for a single uniform latency memory space on NVIDIA GPUs.
 *
 *  Owns the @c vram_shard_core that holds everything but the kernels, and forwards to it; see
 *  @ref dense_vram_nvidia_index_concurrency for how a batch's rows publish on the device. The
 *  kernels come from the fatbin @p kernels_type_ hands out through its static @c bytes, compiled
 *  under its @c capability_k, and a checkpoint load's bounce halves demote through
 *  @p cache_hints_type_. A batch waits through @p wait_type_ for the batches before it to publish.
 */
template <                                                                      //
    nk_dtype_t vector_dtype_,                                                   //
    typename kernels_type_,                                                     //
    typename wait_type_,                                                        //
    typename cache_hints_type_ = dummy_cache_hints_t,                           //
    typename vectors_allocator_type_ = cuda_virtual_memory_allocator<byte_t>,   //
    typename neighbors_allocator_type_ = cuda_virtual_memory_allocator<byte_t>, //
    typename traversals_allocator_type_ = cuda_arena_allocator_t,               //
    typename key_type_ = uuid128_t,                                             //
    typename key_hash_type_ = std::hash<key_type_>                              //
    >
struct vram_nvidia_index {

    /* Components */
    using kernels_t =
        vram_nvidia_kernels<vector_dtype_, kernels_type_, wait_type_, cache_hints_type_, vectors_allocator_type_,
                            neighbors_allocator_type_, traversals_allocator_type_, key_type_, key_hash_type_>;
    using core_t = typename kernels_t::core_t;
    using kernel_table_t = typename kernels_t::kernel_table_t;
    using vendor_t = typename core_t::vendor_t;

    using vectors_allocator_t = typename core_t::vectors_allocator_t;
    using neighbors_allocator_t = typename core_t::neighbors_allocator_t;
    using traversals_allocator_t = typename core_t::traversals_allocator_t;
    using stream_handle_t = typename core_t::stream_handle_t;
    using event_t = typename core_t::event_t;
    using executor_t = typename core_t::executor_t;
    using device_specs_t = typename core_t::device_specs_t;

    /* Scalars and IDs */
    using scalar_t = typename core_t::scalar_t;
    using dot_output_t = typename core_t::dot_output_t;
    using dot_t = typename core_t::dot_t;
    using norms_t = typename core_t::norms_t;
    using vectors_view_t = typename core_t::vectors_view_t;
    using vector_view_t = typename core_t::vector_view_t;
    using node_id_t = typename core_t::node_id_t;
    using node_ids_span_t = typename core_t::node_ids_span_t;
    using distance_t = typename core_t::distance_t;
    using candidates_count_t = typename core_t::candidates_count_t;

    /* Contexts and Shapes */
    using traversal_context_t = typename core_t::traversal_context_t;
    using saved_shape_t = typename core_t::saved_shape_t;
    using columns_t = typename core_t::columns_t;
    using columns_view_t = typename core_t::columns_view_t;

    /* Configs and Results */
    using reserve_capacity_t = typename core_t::reserve_capacity_t;
    using insert_config_t = typename core_t::insert_config_t;
    using insert_result_t = typename core_t::insert_result_t;
    using search_config_t = typename core_t::search_config_t;
    using search_result_t = typename core_t::search_result_t;
    using refine_config_t = dense::refine_config_t;
    using reshard_config_t = dense::reshard_config_t;
    using refine_report_t = typename core_t::refine_report_t;
    using reachability_t = typename core_t::reachability_t;

    /* Plans */
    using refine_plan_t = typename core_t::refine_plan_t;
    using reshard_plan_t = typename core_t::reshard_plan_t;
    using health_plan_t = typename core_t::health_plan_t;
    using save_plan_t = typename core_t::save_plan_t;
    using load_plan_t = typename core_t::load_plan_t;

    /* Geometry and Keys */
    using geometry_t = typename core_t::geometry_t;
    using key_t = typename core_t::key_t;
    using keyed_t = typename core_t::keyed_t;
    using keys_view_t = typename core_t::keys_view_t;

    inline static constexpr nk_dtype_t vector_dtype_k = vector_dtype_;
    inline static constexpr std::size_t max_node_count_k = core_t::max_node_count_k;
    inline static constexpr synchronization_t synchronization_ceiling_k = core_t::synchronization_ceiling_k;

    /** The capability of the quads kit the ladder picked under the fatbin's, surfaced in the
     *  bench reports; read only where the NVIDIA kits are visible, as its initializer is. */
    inline static constexpr nk_capability_t picked_quads_capability_k =
        kernels_t::capability_k & quads_ladder<scalar_t, kernels_t::capability_k>::kit_t::capability_k;

    /** The @p kernel and @p geometry every row keeps, the device storage's allocators, and the
     *  host allocator the keys and the key map sit on, as the core takes them. */
    explicit vram_nvidia_index(nk_kernel_kind_t kernel, geometry_t geometry,
                               vectors_allocator_t const& vectors_allocator = {},
                               neighbors_allocator_t const& neighbors_allocator = {},
                               forkunion_allocator_t const& keys_allocator = {}) noexcept
        : core_(kernel, geometry, vectors_allocator, neighbors_allocator, keys_allocator) {}

    /** Waits for the copies out of the key staging, as the core's @c drain does. */
    status_t drain() noexcept { return core_.drain(); }

    std::size_t size() const noexcept { return core_.size(); }

    /** The first failure that left claimed rows unpublished, as the core's @c status keeps it. */
    status_t status() const noexcept { return core_.status(); }

    std::size_t capacity() const noexcept { return core_.capacity(); }
    std::size_t connectivity() const noexcept { return core_.connectivity(); }
    geometry_t geometry() const noexcept { return core_.geometry(); }
    std::size_t dimensions() const noexcept { return core_.dimensions(); }
    device_specs_t const& device_specs() const noexcept { return core_.device_specs(); }
    cuda_api_t const& api() const noexcept { return core_.api(); }
    cuda_extensions_t const& extensions() const noexcept { return core_.extensions(); }
    nk_kernel_kind_t kernel() const noexcept { return core_.kernel(); }
    bool stores_norms() const noexcept { return core_.stores_norms(); }
    std::size_t row_bytes() const noexcept { return core_.row_bytes(); }
    saved_shape_t saved_shape() const noexcept { return core_.saved_shape(); }
    std::size_t memory_usage() const noexcept { return core_.memory_usage(); }

    /** Every node's key on the host and every key's nodes, as the core keeps them. */
    keyed_t const& keys() const noexcept { return core_.keys(); }

    /**
     *  The key of the visible @p node.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p node is not visible.
     */
    expected<key_t, status_code_t> key_of(node_id_t node) const noexcept { return core_.key_of(node); }

    /** Invokes @p callback for every published node stored under @p key, as of one acquire of the
     *  watermark. */
    template <typename callback_type_>
    void find_each(key_t const& key, callback_type_&& callback) const noexcept {
        core_.find_each(key, callback);
    }

    /** Copies the neighbor rows of the nodes from @p first on into the host @p rows, raw as the
     *  core stores them. */
    status_t neighbors(node_id_t first, std::span<node_id_t> rows) const noexcept {
        return core_.neighbors(first, rows);
    }

    /** The visible nodes stored under @p key. */
    std::size_t count(key_t const& key) const noexcept { return core_.count(key); }

    /** Whether any visible node is stored under @p key. */
    bool contains(key_t const& key) const noexcept { return core_.contains(key); }

    template <typename config_type_>
    candidates_count_t non_zero_expansion_factor(config_type_ const& config) const noexcept {
        return core_.non_zero_expansion_factor(config);
    }

    u32_t build_scratch_bytes_per_warp(u32_t selection_nodes) const noexcept {
        return core_.build_scratch_bytes_per_warp(selection_nodes);
    }

    bool build_scratch_fits(u32_t scratch_bytes_per_warp) const noexcept {
        return core_.kernels().build_scratch_fits(core_, scratch_bytes_per_warp);
    }

    /**
     *  Queues the copy of the stored row of @p node into @p destination on @p stream.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p node is not visible, or @p destination is not as wide as a
     *    row.
     *  - @c unsupported_layout_k The @p destination is not contiguous.
     */
    status_t vector(node_id_t node, nk::vector_span<scalar_t> destination, stream_handle_t stream) const noexcept {
        return core_.vector(node, destination, stream);
    }

    /**
     *  @brief Ensures the index can host at least @p config.capacity entries - a hint, since every
     *      claim grows the storage it needs; the first growth binds the device. Holds the claim
     *      word for the call, unless @p holder is a caller that closed it.
     *
     *  @par Statuses:
     *  - @c unknown_kind_k The metric is not one the kits score for this dtype.
     *  - @c config_mismatch_k The neighbors live on another device, the dimensions are zero, the
     *    connectivity is not a power of two, @p config names another geometry, or no walk fits the
     *    geometry.
     *  - @c contended_k A batch or load is in flight.
     *  - @c overflow_k The capacity passes the ID space or the reserved range.
     */
    expected<std::size_t> reserve(reserve_capacity_t config, claim_holder_t holder = claim_holder_t::plan_k) noexcept {
        return core_.reserve(config, holder);
    }

    /** Grows @p context 's insert staging for batches of up to @p insert_rows rows of the stored
     *  dtype until the capacity, and its arena for inserts under @p config, so no such insert on
     *  it allocates; @c reserve runs first. @c config_mismatch_k for a @p context of another
     *  device and @c out_of_memory_k when the staging or the arena cannot grow. */
    status_t reserve_traversal(traversal_context_t& context, std::size_t insert_rows,
                               insert_config_t config = {}) noexcept {
        return core_.reserve_traversal(context, insert_rows, config);
    }

    std::size_t traversal_memory_usage(std::size_t rows, insert_config_t config = {}) const noexcept {
        return core_.traversal_memory_usage(rows, config);
    }

    /** The bytes a search of @p rows rows under @p config needs, each writing @p width matches. */
    std::size_t traversal_memory_usage(std::size_t rows, std::size_t width, search_config_t config) const noexcept {
        return core_.traversal_memory_usage(rows, width, config);
    }

    std::size_t traversal_memory_usage(std::size_t rows, std::size_t width, search_config_t config,
                                       indexer_heads<scalar_t> const& indexer) const noexcept {
        return core_.traversal_memory_usage(rows, width, config, indexer);
    }

    std::size_t traversal_memory_usage(refine_config_t config, std::size_t targets = 0) const noexcept {
        return core_.traversal_memory_usage(config, targets);
    }

    /**
     *  @brief Inserts @p new_rows under @p keys and contiguous IDs claimed from the watermark,
     *      growing the storage on demand; the batch form, walking every row on @p context.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The @c status keeps it.
     *  - @c config_mismatch_k The @p keys are not one per row, the rows are not as wide as the
     *    index, @p node_ids are neither empty nor one per row, @p context rides another device or
     *    cannot walk, or @c status keeps it.
     *  - @c unsupported_layout_k Rows sit closer than one packed row apart, or @c status keeps it.
     *  - @c unsupported_k The rows' dtype has no device cast into the stored one, or @c status
     *    keeps it.
     *  - @c contended_k Another batch or load is in flight, or the claim word is closed.
     *  - @c overflow_k The rows pass the ceiling or the reserved range, a walker's slice what 32
     *    bits address, or @c status keeps it.
     *  - @c cancelled_k The index keeps it, as @c status says.
     *
     *  With @c deferred_k returns once queued, the rows invisible until @c publish.
     */
    expected<insert_result_t> insert(keys_view_t keys, rows_view_t new_rows, node_ids_span_t node_ids,
                                     insert_config_t config, traversal_context_t& context,
                                     completion_t completion = completion_t::blocking_k) noexcept {
        return core_.insert(keys, new_rows, node_ids, config, context, completion);
    }

    /**
     *  @brief Waits for @p context 's stream to pass a deferred insert, then files its keys and
     *      turns the watermark; the context keeps the insert's telemetry.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p inserted batch is not the one in flight.
     *  - @c device_k Or any status the insert's launches failed with, which @c status keeps.
     */
    status_t publish(insert_result_t const& inserted, traversal_context_t& context) noexcept {
        return core_.publish(inserted, context);
    }

    /**
     *  @brief Inserts one @p new_row under @p key, its node the result's @c first_id; the latency
     *      form, safe from many threads at once, one @p context each.
     *
     *  @par Statuses:
     *  - @c unsupported_layout_k The @p new_row is not contiguous.
     *  - Those of the batch @c insert.
     */
    expected<insert_result_t> insert(key_t const& key, vector_view_t new_row, insert_config_t config,
                                     traversal_context_t& context) noexcept {
        return core_.insert(key, new_row, config, context);
    }

    /**
     *  @brief Finds every query row's nearest published neighbors, ascending with sentinel IDs past
     *      the found ones; the batch form, walking every row on @p context.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The outputs or @p counts hold other than one row per query,
     *    @p distances is narrower than @p node_ids, the queries are not as wide as the index, or
     *    @p context rides another device or cannot walk.
     *  - @c unsupported_layout_k An output's rows stride closer than its width, or query rows sit
     *    closer than one packed row apart.
     *  - @c unsupported_k The queries' dtype has no device cast into the stored one.
     *  - @c overflow_k A walker's slice passes what 32 bits address.
     */
    expected<search_result_t> search(rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                     nk::matrix_span<distance_t> distances, std::span<u32_t> counts,
                                     search_config_t config, traversal_context_t& context,
                                     completion_t completion = completion_t::blocking_k) noexcept {
        return core_.search(queries, node_ids, distances, counts, config, context, completion);
    }

    /**
     *  @brief Finds every query row's nearest neighbors ranked by a lightning indexer over
     *      @p indexer, a dot verb; the batch form, walking every row on @p context.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The index scores by another metric than dot, the outputs or
     *    @p counts hold other than one row per query, the heads or weights disagree with the
     *    queries, rows are not as wide as the index, or @p context rides another device or cannot
     *    walk.
     *  - @c unsupported_layout_k An output's rows stride closer than its width, or query or head
     *    rows sit closer than one packed row apart.
     *  - @c unsupported_k A scan is asked, or the queries' or heads' dtype has no device cast into
     *    the stored one.
     *  - @c overflow_k A walker's slice passes what 32 bits address.
     */
    expected<search_result_t> search(rows_view_t queries, indexer_heads<scalar_t> const& indexer,
                                     nk::matrix_span<node_id_t> node_ids, nk::matrix_span<distance_t> distances,
                                     std::span<u32_t> counts, search_config_t config, traversal_context_t& context,
                                     completion_t completion = completion_t::blocking_k) noexcept
        requires a_floating_scalar<scalar_t>
    {
        return core_.search(queries, indexer, node_ids, distances, counts, config, context, completion);
    }

    /**
     *  @brief Finds one query's nearest published neighbors into the caller's @p node_ids and
     *      @p distances; the latency form, safe from many threads at once, one @p context each.
     *
     *  @par Statuses:
     *  - @c unsupported_layout_k The @p query is not contiguous.
     *  - Those of the batch @c search.
     */
    expected<search_result_t> search(vector_view_t query, std::span<node_id_t> node_ids,
                                     std::span<distance_t> distances, search_config_t config,
                                     traversal_context_t& context) noexcept {
        return core_.search(query, node_ids, distances, config, context);
    }

    /**
     *  @brief Finds one query's nearest neighbors ranked by a lightning indexer over @p indexer, a
     *      dot verb; the latency form, safe from many threads at once, one @p context each.
     *
     *  @par Statuses:
     *  - @c unsupported_layout_k The @p query is not contiguous.
     *  - Those of the batch indexer @c search.
     */
    expected<search_result_t> search(vector_view_t query, indexer_heads<scalar_t> const& indexer,
                                     std::span<node_id_t> node_ids, std::span<distance_t> distances,
                                     search_config_t config, traversal_context_t& context) noexcept
        requires a_floating_scalar<scalar_t>
    {
        return core_.search(query, indexer, node_ids, distances, config, context);
    }

    /**
     *  @brief Refuses a filtered search of one query once its arguments pass, since a host
     *      predicate cannot run inside a device walk; the latency form.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k As the latency @c search refuses.
     *  - @c unsupported_layout_k The @p query is not contiguous.
     *  - @c unsupported_k Every call the checks above pass.
     */
    template <typename predicate_type_>
    expected<search_result_t> search_if(vector_view_t query, std::span<node_id_t> node_ids,
                                        std::span<distance_t> distances, search_config_t config,
                                        predicate_type_&& predicate, traversal_context_t& context) noexcept {
        return core_.search_if(query, node_ids, distances, config, std::forward<predicate_type_>(predicate), context);
    }

    /**
     *  @brief Refuses a filtered search of every query row once its arguments pass, since a host
     *      predicate cannot run inside a device walk; the batch form.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k As the batch @c search refuses.
     *  - @c unsupported_layout_k As the batch @c search refuses.
     *  - @c unsupported_k Every call the checks above pass.
     */
    template <typename predicate_type_>
    expected<search_result_t> search_if(rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                        nk::matrix_span<distance_t> distances, std::span<u32_t> counts,
                                        search_config_t config, predicate_type_&& predicate,
                                        traversal_context_t& context,
                                        completion_t completion = completion_t::blocking_k) noexcept {
        return core_.search_if(queries, node_ids, distances, counts, config, std::forward<predicate_type_>(predicate),
                               context, completion);
    }

    /**
     *  @brief Keeps every left-hand row's graph products, node IDs beside native dots, a dot verb;
     *      the batch form, walking every row on @p context.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The index scores by another metric than dot, the outputs or
     *    @p counts disagree with the rows, the rows are not as wide as the index, or @p context
     *    rides another device or cannot walk.
     *  - @c unsupported_layout_k An output's rows stride closer than its width, or rows sit closer
     *    than one packed row apart.
     *  - @c unsupported_k A scan is asked, or the rows' dtype has no device cast into the stored
     *    one.
     *  - @c overflow_k A walker's slice passes what 32 bits address.
     */
    expected<search_result_t> multiply(rows_view_t left, nk::matrix_span<node_id_t> node_ids,
                                       nk::matrix_span<dot_output_t> products, std::span<u32_t> counts,
                                       search_config_t config, traversal_context_t& context,
                                       completion_t completion = completion_t::blocking_k) noexcept {
        return core_.multiply(left, node_ids, products, counts, config, context, completion);
    }

    /**
     *  @brief Keeps one left-hand row's graph products in the caller's @p node_ids and @p products,
     *      a dot verb; the latency form, safe from many threads at once, one @p context each.
     *
     *  @par Statuses:
     *  - @c unsupported_layout_k The @p left row is not contiguous.
     *  - Those of the batch @c multiply.
     */
    expected<search_result_t> multiply(vector_view_t left, std::span<node_id_t> node_ids,
                                       std::span<dot_output_t> products, search_config_t config,
                                       traversal_context_t& context) noexcept {
        return core_.multiply(left, node_ids, products, config, context);
    }

    /**
     *  @brief Walks every token by the best of its query heads, folding every node it scores into
     *      @p sink through the attend kernel the code object holds over the sink's type; the batch
     *      form, walking every token on @p context.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The index scores by another metric than dot or keeps no dimensions,
     *    the queries are not as wide as the index, the heads' scratch fits no walk, or @p context
     *    rides another device or cannot walk.
     *  - @c unsupported_layout_k Query rows sit closer than one packed row apart.
     *  - @c unsupported_k A scan is asked, or the queries' dtype has no device cast.
     *  - @c shape_mismatch_k The @p heads_count is zero or does not divide the rows.
     *  - @c overflow_k A walker's slice passes what 32 bits address.
     */
    template <an_attend_sink sink_type_>
    expected<search_result_t> attend(rows_view_t queries, std::size_t heads_count, sink_type_ const& sink,
                                     search_config_t config, traversal_context_t& context,
                                     completion_t completion = completion_t::blocking_k) noexcept {
        return core_.attend(queries, heads_count, sink, config, context, completion);
    }

    /**
     *  @brief Walks one token by the best of its @p heads into @p sink; the latency form, safe
     *      from many threads at once, one @p context each.
     *
     *  @par Statuses:
     *  - Those of the batch @c attend.
     */
    template <an_attend_sink sink_type_>
    expected<search_result_t> attend(vectors_view_t heads, sink_type_ const& sink, search_config_t config,
                                     traversal_context_t& context) noexcept {
        return core_.attend(heads, sink, config, context);
    }

    /** Walks an @c attend of @p heads_count heads into @p sink under @p config runs at once; zero
     *  when its scratch fits no walk or before the first growth. */
    template <an_attend_sink sink_type_>
    std::size_t concurrent_walks(search_config_t config, std::size_t heads_count,
                                 sink_type_ const& sink) const noexcept {
        return core_.concurrent_walks(config, heads_count, sink);
    }

    /** Rows an @c insert under @p config walks at once; zero before the first growth. */
    std::size_t concurrent_inserts(insert_config_t config) const noexcept { return core_.concurrent_inserts(config); }

    /**
     *  @brief Opens one refinement round over the published nodes on @p context 's stream, as the
     *      core's @c plan_refine does.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p context rides another device or cannot launch.
     *  - @c overflow_k A restitch warp's slice passes what 32 bits address.
     *  - @c out_of_memory_k A column, a mirror, the arena or the counters cannot be placed.
     */
    expected<refine_plan_t> plan_refine(refine_config_t config, traversal_context_t& context) noexcept {
        return core_.plan_refine(config, context);
    }

    /**
     *  @brief One refinement round driven to its end on the calling thread.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p context rides another device or cannot launch.
     *  - @c out_of_memory_k A column, a mirror, the arena or the counters cannot be placed.
     *  - @c device_k A launch or a copy failed.
     */
    expected<refine_report_t> refine(refine_config_t config, traversal_context_t& context) noexcept {
        return core_.refine(config, context);
    }

    /**
     *  @brief Opens a reshard of @p sources into @p targets on @p context 's stream, as the core's
     *      @c plan_reshard does, under the claim words its caller closed: this index alone into two
     *      or more empty targets.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k An empty list, a null index, or an index listed twice.
     *  - @c unsupported_k A nonzero shard capacity, or any shape but this index alone into two or
     *    more targets.
     *  - @c config_mismatch_k This index among the targets, a non-empty target, one of another
     *    device, metric or geometry, or a @p context of another device or one that cannot launch.
     *  - @c contended_k This index's or a target's claim word is open.
     *  - @c overflow_k Part slots past the 32-bit IDs.
     *  - @c out_of_memory_k A column, a mirror, the arena or the counters cannot be placed.
     */
    expected<reshard_plan_t> plan_reshard(std::span<vram_nvidia_index* const> sources,
                                          std::span<vram_nvidia_index* const> targets, reshard_config_t config,
                                          traversal_context_t& context, std::size_t rows) noexcept {
        return core_.plan_reshard(sources, targets, &vram_nvidia_index::core_, config, context, rows);
    }

    /** @ref plan_reshard of the rows this index holds now. */
    expected<reshard_plan_t> plan_reshard(std::span<vram_nvidia_index* const> sources,
                                          std::span<vram_nvidia_index* const> targets, reshard_config_t config,
                                          traversal_context_t& context) noexcept {
        return plan_reshard(sources, targets, config, context, size());
    }

    /**
     *  @brief One @ref plan_reshard driven to its end on the calling thread.
     *
     *  @par Statuses:
     *  - Those of @ref plan_reshard, then @c device_k when a launch or a copy failed.
     */
    expected<refine_report_t> reshard(std::span<vram_nvidia_index* const> sources,
                                      std::span<vram_nvidia_index* const> targets, reshard_config_t config,
                                      traversal_context_t& context) noexcept {
        return core_.reshard(sources, targets, &vram_nvidia_index::core_, config, context);
    }

    /**
     *  @brief Opens a health check of the rows published now on @p context 's stream.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p context rides another device or cannot launch.
     *  - @c out_of_memory_k A column or the counters cannot be placed.
     */
    expected<health_plan_t> plan_health(traversal_context_t& context) noexcept { return core_.plan_health(context); }

    /**
     *  @brief Measures reachability both ways from one seeded root on the calling thread, as the
     *      RAM health check does.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p context rides another device or cannot launch.
     *  - @c out_of_memory_k A column or the counters cannot be placed.
     *  - @c device_k A launch or a copy failed.
     */
    expected<reachability_t> health(traversal_context_t& context) noexcept { return core_.health(context); }

    /**
     *  Opens a save into @p columns under @p synchronization on @p stream.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p synchronization is @c concurrent_k, or @p columns are too
     *    short for the rows.
     */
    expected<save_plan_t> plan_save(columns_t columns, synchronization_t synchronization,
                                    typename executor_t::stream_t const& stream) const noexcept {
        return core_.plan_save(columns, synchronization, stream);
    }

    /**
     *  @brief Serializes every row under the watermark into @p columns on the calling thread,
     *      crossing through the caller's page-locked @p staging.
     *
     *  @par Statuses:
     *  - @c config_mismatch_k The @p synchronization is @c concurrent_k, @p columns are too short
     *    for the rows, or @p staging holds less than two rows.
     */
    status_t save(columns_t columns, synchronization_t synchronization, typename executor_t::stream_t const& stream,
                  bytes_span_t staging) const noexcept {
        return core_.save(columns, synchronization, stream, staging);
    }

    /**
     *  @brief Opens a load of @p rows at the watermark on @p stream through the core's
     *      @c plan_load, growing an index that never grew.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The @c status keeps it.
     *  - @c overflow_k The rows pass the ceiling or the reserved range, or @c status keeps it.
     *  - @c contended_k A batch or load is in flight.
     *  - @c cancelled_k, @c config_mismatch_k, @c unsupported_k or @c unsupported_layout_k
     *    The index keeps it, as @c status says.
     */
    expected<load_plan_t> plan_load(std::size_t rows, typename executor_t::stream_t const& stream,
                                    claim_holder_t holder = claim_holder_t::plan_k,
                                    std::span<cuda_part_source_t const> sources = {}) noexcept {
        return core_.plan_load(rows, stream, holder, sources);
    }

    /**
     *  @brief Appends the whole source on the calling thread, as the core's one-shot @c load does.
     *
     *  @par Statuses:
     *  - @c uninitialized_k The @c status keeps it.
     *  - @c config_mismatch_k The @p columns or @p keys are shorter than @p rows, refused before a
     *    row is claimed, or @c status keeps it.
     *  - @c overflow_k The rows pass the ceiling or the reserved range, or @c status keeps it.
     *  - @c contended_k A batch or load is in flight.
     *  - @c cancelled_k, @c unsupported_k or @c unsupported_layout_k The index keeps it,
     *    as @c status says.
     */
    status_t load(columns_view_t columns, keys_view_t keys, std::size_t rows, iota_view<node_id_t> source_range,
                  typename executor_t::stream_t const& stream) noexcept {
        return core_.load(columns, keys, rows, source_range, stream);
    }

    /** The core, through which a load plan reads another shard's rows. */
    core_t const& core() const noexcept { return core_; }

  private:

    /** The sharded index walks its shards under one snapshot of their watermarks, merges their
     *  attends on its first device, and publishes or fails their batches together; a reshard
     *  maps every shard of a fold bin for the bin's other devices. */
    template <typename, nk_dtype_t, typename, typename, typename, typename>
    friend struct vram_nvidia_indexes;
    template <typename, template <typename> class shards_atomic_ref_template_, typename, typename>
    friend struct util::shard_set;
    template <typename, typename, typename>
    friend struct util::vram_shard_fanout;
    template <typename, typename>
    friend struct vram_nvidia_reshard_plan;

    expected<node_id_t> claim_(std::size_t rows) noexcept { return core_.claim_(rows); }
    std::size_t claimed_() const noexcept { return core_.claimed_(); }
    void unclaim_(std::size_t rows) noexcept { core_.unclaim_(rows); }
    status_t publish_(std::size_t first, std::size_t rows) noexcept { return core_.publish_(first, rows); }
    status_t fail_(status_t failure) noexcept { return core_.fail_(failure); }
    status_t zero_telemetry_(traversal_context_t& context) const noexcept { return core_.zero_telemetry_(context); }
    status_t close_() noexcept { return core_.close_(); }
    void reopen_() noexcept { core_.reopen_(); }
    void forget_() noexcept { core_.forget_(); }
    void publish_keys_(iota_view<node_id_t> range) noexcept { core_.publish_keys_(range); }
    key_t* device_keys_() const noexcept { return core_.device_keys_(); }
    status_t map_nodes_(std::size_t rows) noexcept { return core_.map_nodes_(rows); }
    void share_with_(std::bitset<gpu_devices_capacity_k> devices) noexcept { core_.share_with_(devices); }

    status_t grant_(std::bitset<gpu_devices_capacity_k> devices) noexcept { return core_.grant_(devices); }

    expected<insert_result_t> submit_insert_(keys_view_t keys, rows_view_t new_rows, node_id_t first_id,
                                             node_ids_span_t assigned_ids, traversal_context_t& context,
                                             insert_config_t config) noexcept {
        return core_.submit_insert_(keys, new_rows, first_id, assigned_ids, context, config);
    }

    /** The bytes a sharded walk under the launch record @p config needs, beside any indexer
     *  @p heads. */
    std::size_t traversal_memory_usage(std::size_t rows, vram_search_config_t config) const noexcept {
        return core_.traversal_memory_usage(rows, config);
    }
    std::size_t traversal_memory_usage(std::size_t rows, vram_search_config_t config,
                                       indexer_heads<scalar_t> const& indexer) const noexcept {
        return core_.traversal_memory_usage(rows, config, indexer);
    }

    template <typename heads_type_ = dummy_heads_t>
    expected<search_result_t> submit_search_(rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                             nk::matrix_span<distance_t> distances, traversal_context_t& context,
                                             vram_search_config_t config, std::size_t visible,
                                             heads_type_ const& heads = {}) noexcept {
        return core_.kernels().submit_search_(core_, queries, node_ids, distances, {}, context, config, visible, heads);
    }

    expected<search_result_t> submit_multiply_(rows_view_t left, nk::matrix_span<node_id_t> node_ids,
                                               nk::matrix_span<dot_output_t> products, std::span<u32_t> counts,
                                               traversal_context_t& context, vram_search_config_t config,
                                               std::size_t visible) noexcept {
        return core_.kernels().submit_multiply_(core_, left, node_ids, products, counts, context, config, visible);
    }

    /** The sharded index's launches on @p context 's stream, each resolving this shard's kernel
     *  table there once. */
    status_t launch_resolve_matches_(node_id_t const* ids, distance_t const* distances, u32_t walked,
                                     byte_t const* keys, vram_ranking_t const& ranking, u32_t queries_count,
                                     traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_resolve_matches_(*kernels, ids, distances, walked, keys, ranking, queries_count,
                                             context.stream());
    }

    status_t launch_merge_matches_(vram_ranking_t const& gathered, std::size_t block_bytes, u32_t shards,
                                   vram_ranking_t const& ranking, u32_t queries_count,
                                   traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_merge_matches_(*kernels, gathered, block_bytes, shards, ranking, queries_count,
                                           context.stream());
    }

    rows_view_t staged_queries_(traversal_context_t const& context, std::size_t rows) const noexcept {
        return core_.staged_queries_(context, rows);
    }

    status_t launch_gather_vectors_(std::span<vram_gathered_row_t const> rows, rows_span_t outputs,
                                    traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_gather_vectors_(*kernels, rows, outputs, context.stream());
    }

    status_t launch_sum_counts_(std::span<std::size_t const> counts, std::size_t* total,
                                traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_sum_counts_(*kernels, counts, total, context.stream());
    }

    status_t launch_resolve_products_(nk::matrix_view<node_id_t> ids, nk::matrix_view<dot_output_t> products,
                                      std::span<u32_t const> scored, vram_ranking_t const& ranking,
                                      traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_resolve_products_(*kernels, ids, products, scored, ranking, context.stream());
    }

    status_t launch_compact_products_(vram_ranking_t const& gathered, std::size_t block_bytes, u32_t shards,
                                      u32_t queries_count, vram_products_tape_t const& tape,
                                      std::span<std::size_t> scored,
                                      traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_compact_products_(*kernels, gathered, block_bytes, shards, queries_count, tape, scored,
                                              context.stream());
    }

    status_t launch_nominate_keys_(vram_ranking_t const& gathered, std::size_t block_bytes, u32_t shards,
                                   std::span<u32_t const> query_offsets, vram_ranking_t const& nominees,
                                   traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_nominate_keys_(*kernels, gathered, block_bytes, shards, query_offsets, nominees,
                                           context.stream());
    }

    status_t launch_maxsim_rescore_(rows_view_t queries, std::span<u32_t const> query_offsets,
                                    std::span<std::size_t const> nominee_offsets,
                                    std::span<vram_gathered_row_t const> entries,
                                    nk::matrix_span<dot_output_t> partials,
                                    traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_maxsim_rescore_(*kernels, queries, query_offsets, nominee_offsets, entries, partials,
                                            context.stream());
    }

    status_t launch_maxsim_fold_(nk::matrix_span<dot_output_t> partials, std::size_t block_bytes, u32_t shards,
                                 std::span<u32_t const> query_offsets, std::span<std::size_t const> nominee_offsets,
                                 std::span<f64_t> sums, traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_maxsim_fold_(*kernels, partials, block_bytes, shards, query_offsets, nominee_offsets, sums,
                                         context.stream());
    }

    status_t launch_top_k_(std::span<f64_t> sums, vram_products_tape_t const& nominated, std::size_t wanted,
                           vram_products_tape_t const& tape, std::span<std::size_t> scored,
                           traversal_context_t const& context) const noexcept {
        auto const [kernels, status] = kernels_t::kernel_table_of(context);
        if (failed(status)) return status;
        return core_.launch_top_k_(*kernels, sums, nominated, wanted, tape, scored, context.stream());
    }

    core_t core_;
};

} // namespace unum::usearch::dense
