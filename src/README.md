# The C Interface Implementation

`c/usearch/*.h` declares the C ABI every binding consumes, and this directory implements it over the header-only engine in `include/usearch/`.
None of it is a public header: the C libraries, the C test and every binding link the objects these files compile into.

## Files

- `types.cpp` answers the library-wide probes of `types.h`: the version, the capability levels compiled and available, an outcome's status, and the spelling of every closed set in both directions.
- `lib.hpp` holds what every modality's dispatch shares: the executor and arena handles, the holding call, and the outcome, progress and output helpers.
- `classes.hpp` holds the CPU and GPU classes: what each lowers to, which ones this build compiled, the ladders a dispatch walks and the class a placement picks, without asking the machine.
- `sequence_kits.hpp`, `shapes_kits.hpp`, `geospatial_kits.hpp` and `dense_kits.hpp` name the kit each GPU class runs and the device code each vendor's unit embeds, so class units, kernel units and tests share one copy.
- `sequence_kernels.hpp` names the family of kernels each sequence score runs, so every modality's units read it without StringZilla's kernels.
- `dense_index.cuh` holds the body of every verb `dense_index.h` declares: the handle owning one picked variant through its residency's verb table, the ladders that pick it, and each verb as one visit over five residencies apiece.
- `dense_index.cpp` exports the dense verbs as one forward apiece, compiled with the host compiler for every build, and includes no tower.
- `executor.cuh` holds the bodies of the executor, arena and outcome verbs of `types.h`, and `executor.cpp` exports them as one forward apiece, so a core replacing a modality's shim still links them.
- `dense_punned.cuh` is what the dispatch unit and the class units agree on, and includes no tower: the verb table `dense_verbs<residency>` one variant compiles, every entry taking `(index, inputs, outputs, config, executor, ticks)` as C++ composites, the `dense_class_tables<residency, class>` a class unit instantiates, and `punned_dense_index<residency>`, the picked table beside its `void*` index.
- `dense_specializations.cuh` is the one place dense variants are enumerated: the residency aliases, the static bodies of `specialized_index<indexes>` each table entry points at, and the fold over `dense_dtypes_t` that keeps the variants a class advances.
- `dense/ram_variants_<class>.cpp`, `dense/nvme_variants_<class>.cpp` and `dense/vram_variants_<class>.{hip,cpp}` are the class units, each one line instantiating `dense_class_tables` for its residency and class.
- `basic_punned.cuh` is what the basic dispatch units and class units agree on, and includes no tower: the crossings of keys and tapes, the verb table `basic_verbs<traits, residency>`, the `basic_class_tables<traits, residency, class>`, `punned_basic_index<traits, residency>`, and each modality's traits and geometry, with the composites each C argument structure lowers onto once in the dispatch unit; variants only return statuses, and only `*_index.cuh` writes outcomes.
- `basic_specializations.cuh` holds what the basic modalities' variants share: the fan-outs that insert and search through an executor, each residency's lookups and cursors, the GPU verbs every NVIDIA variant calls, and the static bodies of `specialized_variant<traits, variant>` each table entry points at.
- `sequence_specializations.cuh`, `shapes_specializations.cuh` and `geospatial_specializations.cuh` spell each modality's variants, such as `sequence_ram_variant<cpu_class>` and `shapes_ram_variant<scalar, cpu_class>`, with their NVMe and NVIDIA siblings, the `<modality>_variants_of` each class compiles per residency, and the `variant_bodies<traits>` that freeze, describe and place one variant.
- `basic_index.cuh` holds the one handle over a modality's picked variant, the CPU and GPU ladders, and every verb once, each modality's traits supplying only what differs.
- `sequence_index.cuh`, `shapes_index.cuh` and `geospatial_index.cuh` hold each modality's handle, cursor and plans over `basic_index.cuh`, and the spellings of its metrics or relations.
- `sequence_index.cpp`, `shapes_index.cpp` and `geospatial_index.cpp` export `sequence_index.h`, `shapes_index.h` and `geospatial_index.h` from those headers, one forward per verb.
- `sequence_folding.cpp` picks the host fold the sequence GPU variants call, apart from the sequence exports.
- A core built from these sources may include a modality's `.cuh` and define that modality's exports itself, linking every other object unchanged.
- `arrow.cpp` implements `arrow.h`: Arrow columns read into views, and views exported as Arrow columns in place.
- `<modality>/cpu_variants_<class>.cpp` are their class units, each instantiating its modality's RAM and NVMe tables for the class, and `<modality>/vram_variants_nvidia.cpp` holds the modality's NVIDIA table beside a `vram_kernels_nvidia_<key>.cu` per metric or dtype, where geospatial's one `vram_variants_nvidia.cu` compiles both ways.

## Call Path

Every exported verb crosses four steps: the router admits and holds the call, the dispatch picks a variant once per handle, the variant forwards to an engine template, and the executor that runs it owns the scratch.

### Routing

Every exported verb takes one argument structure, and its body is a `serve_` function the router calls:

```cpp
inline static prepared_call_t serve_dense_search(usearch_dense_search_t& arguments) noexcept {
    prepared_call_t prepared;
    usearch_outcome_t* const outcome = &prepared.outcome;
    // ... validate the shapes, claim the arena, carve the outputs
    visit_punned(*arguments.index, [&]<vendored_residency_t residency_>(punned_dense_index<residency_> punned) noexcept {
        /* punned.verbs.search(punned.index, ...) */
    });
    return prepared;
}

USEARCH_EXPORT void usearch_dense_search(usearch_dense_search_t* arguments) { route<&serve_dense_search>(arguments); }
```

- `route<serve>` clears the call's outputs, claims the executor and serves the body on the submitting thread or hands it to the pool, as described under [Holding Calls](#holding-calls).
- The body records every step's status into the outcome it answers, which the router publishes once it let go of everything the call held.
  A path that forgot to report finishes `usearch_status_internal_k` rather than hanging its waiters.
- `visit_punned` reaches the table of the handle's residency, whose entries cast the handle's `void*` index back to its variant and forward to the engine's sharded index templates from `include/usearch/dense/`.

The variants are aliases over those templates, keyed by the storage dtype and the class:

- `ram_indexes<dtype, cpu_class>` → `dense::ram_indexes<uuid128_t, quads_kit_of<dtype, cpu_class>, tiles_kit_of<...>, elementwise_kit_of<cpu_class>, narrowing_kit_of<...>, visits_kit_of<cpu_class>, waiter_of<cpu_class>, ...>`, each kit its ladder's pick under the class's NumKong mask, with the class's atomic reference and cache hints last.
- `nvme_indexes<dtype, cpu_class>` → `dense::nvme_indexes<uuid128_t, ...>` over the same five kits.
- `vram_nvidia_indexes<dtype, gpu_class>` → `dense::vram_nvidia_indexes<uuid128_t, dtype, dense_nvidia_fatbin<gpu_class, dtype>, fu::preferred_cache_hints_t>`, the fatbin of one dtype's kernels stating the class's NumKong mask as its `capability_k`, and `vram_amd_indexes<dtype, gpu_class>` likewise over `dense::vram_amd_indexes` and `dense_amd_code_object<gpu_class, dtype>`.
- `vram_apple_indexes<dtype, gpu_class>` → `dense::vram_apple_indexes<uuid128_t, dtype, numkong_capabilities_of(gpu_class)>`, one variant per Apple class, each compiling its own library at first use.

A variant's executor type is its residency, so `vendored_residency_of`, `is_ram_index`, `is_nvme_index` and `is_vram_index` read it rather than a second tag that could disagree.
Every residency fills every entry: an NVMe view answers `read_only_k` for each mutation, and a device variant `unsupported_k` for what only a host walk takes.
`insert` is one plan with a task per slice that publishes every entry at once, and the plans of refine and reshard, like cursors, live behind a `void*` their own entries run and free, each operation opened through its own entry and driven by `drive_plan`, a call naming no plan through a one-shot one.
Rows reach every variant in the caller's scalar as a `dense::rows_view_t`, and each variant imports them into its stored scalar per thread, in scratch its executor already owns, so the C layer never stages a row.
Scores reach the arena as the ABI's `double` straight from the engines, and row outputs export into the scalar the caller asks for.
A `usearch_progress_t` with a handler slices a batch into its `steps`, ten unless the caller asks otherwise, each handed to the engine whole and reported once; without a handler the call is one slice, and a GPU engine windows a large one through its own staging.
`progress_ticks_t` keeps that rule in one place, and forwards every barrier of a verb that counts its own units, a checkpoint's shards or each phase of a round, so a long phase stays watchable.

### Dispatch

`init_ram`, `init_vram`, `load_*` and `view_nvme` lower the runtime geometry onto one variant:

1. `with_variant` maps the quantization onto a NumKong dtype, and the metric onto a kernel kind: the numeric dtypes speak inner, angular and euclidean, while the bit-packed `u1x8` speaks inner, hamming and jaccard.
   A dtype the build's `USEARCH_DENSE_DTYPES` left out of `dense_dtypes_t` answers `usearch_status_unsupported_k`.
2. `make_index` picks the class for the residency, walking a ladder newest first, as [RAM](#ram), [VRAM](#vram) and [NVMe](#nvme) describe.

A CPU class is its parent plus a delta.
`numkong_capabilities_of` lowers it onto NumKong's cumulative compute mask, `parent_class_of` names the rung it degrades to, and `waiter_for_cpu_class`, `atomic_ref_for_cpu_class` and `cache_hints_for_cpu_class` pick its ForkUnion primitives.
A variant exists only where it advances past its parent: `variant_advances` compares the picked 4-way and tiles kits and the ForkUnion masks at compile time, and a class table without a variant of the dtype sends the walk to the next rung.
The handle records the class it picked once, at construction, which `usearch_dense_describe` reports as `cpu_class` on RAM and NVMe and `gpu_class` on VRAM.

### Executors & Arenas

Scratch belongs to the executor, never to the call.
Every buffer a verb only works through, imported rows, walk frontiers, tiles, comes from where the verb runs: a thread's arena on a CPU, a slot's allocator on NVMe, a stream's staging on a GPU.
The engine running there sizes and reuses it, and the executor rewinds it once per verb.
A call's arena holds the outputs alone, the results that outlive the call, so neither the C layer nor an argument structure ever stages or allocates on a verb's behalf.

`usearch_executor_handle_t` holds the topology a RAM or NVMe executor was spawned over, the call holding it, and one residency's executor.
The executor is a `std::variant` of `ram_executor<fu::pool_t>`, `nvme_executor_t` and, per GPU vendor built, `cuda_executor_t`, `hip_executor_t` or `metal_executor_t`, whose alternative is the kind tag.
A verb whose executor kind does not match the handle's residency answers `usearch_status_device_k`.
A null executor builds one for that call alone, with no pool, thread, ring or stream: the calling thread on RAM, blocking reads on that thread on NVMe, and each device's null legacy stream on VRAM.

`usearch_arena_handle_t` owns a growing arena of host pages and, made with a VRAM executor, one of device memory on its first device beside one of page-locked host memory.
Its `outputs_residency` names the side the caller reads: `publish` uploads what the host computed for a VRAM arena, and `transfer` queues a download of what the device computed for a page-locked one behind the kernels, so a deferred search still ends on its stream.
`hold_arena` holds it for one call, and `rewind_arena` then frees the previous call's outputs, after refusing:

- an arena on another device than the call computes on, with `usearch_status_device_k`;
- an arena another call holds, with `usearch_status_contended_k`;
- an input that lies inside the arena, with `usearch_status_invalid_argument_k`.

`carve` then hands out the call's outputs, and the router lets go of the arena just before the final store, so a waiter that sees the status may reuse it at once.

### Holding Calls

Every call enters through `route<serve>`, and one call holds an executor at a time:

- It clears the call's outputs through the `clear_outputs` overload in `outputs.hpp` first, so a call refused at any later step leaves none and no body clears them.
- It refuses a completion holding no enumerator with `usearch_status_invalid_argument_k`, before anything is taken.
- A call without an executor runs inline through `run_alone`, which raises the handle counts, holds the arena, serves the body, lets go of the arena, publishes, then lowers the counts.
- A call on an executor takes `holding_call.claim` by exchange; a call finding it held finishes `usearch_status_contended_k`, and nothing queues.
- It raises `named_calls` on every index, cursor, plan and arena it names, which every free and every reshard naming the handle waits to fall to zero.
- A blocking call, or a deferred one on a pool that needs its caller, is served on the submitting thread.
- A deferred call on a caller-exclusive pool copies its arguments into `holding_call.delegated_arguments` and is handed to the pool with `fu_pool_unsafe_for_threads`: the pool's first worker serves the body and runs `end_call` while the others return at once, and the body's fan-outs fork the other threads as a caller's would.
- The next call, a drain and a free first take the claim, then await the dispatch the pool's first worker finished in, which waits at most for the tail of its slice; only the claim holder joins or parks the pool, as exactly one thread joins each split dispatch.
- `rewind_arena` rewinds the arena and advances its generation in the body, so a call refused earlier leaves the outputs of the call before it readable.
- `end_call` lets go of the arena, gives back the claims, publishes the message and the status, then lowers the counts, so a close waiting on a handle returns only once the outcome is final.
  A reshard, whose lists are the caller's arrays, and a call that half made a plan lower the counts before they publish.
- `usearch_arena_close` holds the arena until its memory is gone and refuses while its outputs are held; `usearch_arena_free` never refuses.
- Drains and frees wait for the claim to fall free and take it in `take_idle_claim`, where a call would finish contended; a drain holds it through the park and the device drain, and one from a body's own thread answers contended.
- A close records what its last drain found before it destroys the streams, and `finished` answers with that for an arena freed later, so memory a failed device may still write is never freed.
- A call after one that answered `device` drains every stream before it reuses their scratch, as the stream callback that finished the failed one could make no driver call; a drain that fails gives the scratch of every stream up.
- `usearch_executor_follow` tries the claim instead, answering `contended` while a call holds it, then takes the GPU executor's own claim, as a device Arrow export does.

## RAM

A RAM handle walks `cpu_ladder_t` newest first, asking each compiled rung whose NumKong, StringZilla and ForkUnion capabilities the machine reports for its variant of the dtype, and ending on the serial floor.
A monoversioned build's ladder holds its one `monoversioned` class, whose masks are the ones the libraries compiled.
On x86 it reads `intel_diamond` → `intel_granite` → `intel_sapphire` → `amd_genoa` → `intel_icelake` → `intel_skylake` → `intel_sierra` → `intel_haswell`, on Arm `nvidia_vera` → `apple_m4` → `aws_g5` → `apple_m2` → `aws_g2`, then `alibaba_c930` on RISC-V, `loongson_3a6000` on LoongArch, `ibm_power10` on Power, and `wasm64_extended` → `wasm32_v128` on WebAssembly.
A `cpu_class_ceiling` intersects its NumKong, StringZilla and ForkUnion masks with the machine's, so the walk takes the newest rung fitting both, and a class the machine lacks narrows the pick rather than refusing it.

## VRAM

A VRAM handle reads the named USearch ordinals off the process device listing, and each device takes the newest class at or under `gpu_class_ceiling` whose unit the driver loads on it, `nvidia-ampere` through `apple-metal10`; mixed vendors or classes refuse with `config_mismatch_k`, and a device no class runs on with `unsupported_k`.
VRAM verbs all run inline, since each reads its device results back before it finishes.

## NVMe

An NVMe view walks the same ladder as RAM over the classes that compiled an NVMe unit; a storage walk shares a few counters and never waits, so a class advancing only by its waiter or reference compiles no NVMe unit and its parent serves.
`usearch_dense_view_nvme` reads the checkpoint's header, adopts its geometry and metric, and opens every part in place, optionally on one device or directory per part.
The result is a read-only `dense::nvme_indexes` view, so every mutating verb answers `usearch_status_read_only_k`.
`usearch_executor_for_nvme` spawns threads that each open an I/O engine keeping 64 reads in flight.
Kernel paths take the first engine the host admits, from `io_uring` through Linux AIO to blocking reads.
Transport identifiers such as `trtype:PCIe` need an SPDK build, `USEARCH_WITH_LINUX_SPDK`, with hugepages for PCIe controllers alone, and one executor never mixes them with kernel paths.
The NVMe class units score with the same kits as the RAM ones, since the transport is the executor's runtime choice rather than a template parameter.

## Other Modalities

A sequence or shapes handle holds one `basic::ram_indexes`, one shard per memory domain on the heap, with every value owned by its node record: a `sz::string` of a fixed-size sketch, where the metric has one, followed by the sequence's bytes, or a `shapes::shapes_packed_matrix` of the shape's points in `f16` or `f32`.
Their ladders are shorter than dense's, over the classes where StringZilla's overlap and minhash kits, the spectrum kits or NumKong's shapes and geospatial kits advance on their parent's.
Sequence, shapes and geospatial compile the same classes, each into a RAM and an NVMe unit, and a modality whose kits do not advance at a class falls back through its kit chain to the next lower generation.

- `insert` builds the batch's values on every thread from the index's allocator, sizes every thread's context and metric, and only then plans the batch, so nothing fails after the dispense.
- `search` writes each query's nearest from the walk's candidates, narrowed by the predicate a quad of keys at a time when it is cheap, or once per settled round when it is expensive.
- Containment and overlap distances are reported from zero to one, rather than as the kernels' fixed point.
- Checkpoints are one SafeGraphs monolith for a lone live shard, or one part per live shard beside a `.json` manifest, whose metric token is `protein-alignment`, `dna-overlap`, `utf8-containment`, `chamfer`, `hausdorff`, `gromov-wasserstein`, `wasserstein-procrustes`, `warping-procrustes`, `protein-superposition` or `rna-superposition`, with `connectivity`, the folded costs and `points` in the provenance.

`refine` and `reshard` run rounds on RAM indexes and on NVIDIA, AMD and Apple GPUs, while NVMe views refuse them as read-only, `sample` serves RAM ones, and a cursor opens at start keys and reports links there, while `view_ram` answers `usearch_status_unsupported_k`.

## Compilation Units

The dispatch unit visits five residencies and compiles at the baseline instruction set, never seeing a tower.
Each class unit compiles its variants with the class's own flags into a table of function pointers, every body `static` or a static member of a template over the variant's own types, so no body compiled under a class's flags merges into a baseline caller.

- `usearch_dense_ram_variants` collects the CPU class units.
  `src/CMakeLists.txt` restates the lineage row for row: `usearch_dense_ram_variant(<class> <CLASS> OVER <parent> <kits>...)` unions the parent's flags with those of every delta kit that compiled, and the unit exists only when its parent does and some delta compiled, which the dispatch units read as `USEARCH_TARGET_<CLASS>`, the one gate of that class's variants in every list and ladder.
- `usearch_dense_nvme_variants` reuses those flags for the classes whose kits a storage walk tells apart, so `alibaba_c930` and the WebAssembly classes take none.
- A monoversioned build compiles `<modality>/<residency>_variants_monoversioned.cpp` alone in each CPU row, with the flags of every capability the libraries enabled.
- `usearch_dense_vram_variants_nvidia_<class>` embeds one NVIDIA class's fatbin per dtype, each compiled by NVCC device-only from `dense/vram_kernels_nvidia_<dtype>.cu` for the class's own architecture alone: `sm_80` with its PTX, `sm_89`, `sm_90a`, `sm_100f` and `sm_120f`.
  The class unit `dense/vram_variants_nvidia_<class>.cpp` holds the host variants, finding each dtype's fatbin in the table `dense_nvidia_<class>_bundles` CMake writes in `dense_dtypes_t` order, and the device units include `classes.hpp` for the class's ceiling rather than the specializations, whose CPU metrics would bring NumKong's own kernels into every pass.
  Nothing links `libcuda` or the CUDA runtime: `cuda_api_t::load` opens the driver through entry points it declares itself, once per process at the first VRAM call, and Clang's host-only pass builds the variants.
- `usearch_dense_vram_variants_amd_<class>` embeds one AMD class's code object per dtype, compiled for its own processors, and the CDNA3 floor for CDNA4 too.
  Its kernels sit in `dense/vram_kernels_amd_<dtype>.hip`, compiled device-only once per class beside the class unit, which names none of them.
  Nothing links `libamdhip64`: `hip_api_t::load` opens it through entry points it declares itself, so host units need no ROCm headers.
- `usearch_dense_vram_variants_apple` compiles the Apple variants as plain C++, one unit per Apple class, their kernels compiled from embedded source at first use.
  Nothing links Metal, Foundation or `libobjc`: `metal_api_t::load` opens them.
- `usearch_sequence_cpu_variants`, `usearch_shapes_cpu_variants` and `usearch_geospatial_cpu_variants` collect each modality's class units, `<modality>/cpu_variants_<class>.cpp`, each instantiating its RAM and NVMe tables, under the flags the dense rows computed for `intel_haswell`, `intel_skylake`, `aws_g2`, `apple_m2`, `alibaba_c930`, `ibm_power10` and `wasm64_extended`.
- `usearch_<modality>_vram_variants_<class>` embeds a basic modality's NVIDIA fatbins or AMD code objects, one per sequence metric or shapes family and width and one for geospatial: on a multiversioned NVIDIA build the Ampere floor alone, datacenter Blackwell adding its packed `f16` Chamfer and Hausdorff, and on AMD every kept class, over its own wavefront.
  `usearch_sequence_vram_variants_apple` and `usearch_shapes_vram_variants_apple` compile for the Apple7 floor alone, splicing StringZilla's and NumKong's Metal sources, while geospatial sets and `f32` shapes have no Apple kernel.
- `usearch_punned` - `types.cpp`, `arrow.cpp`, `executor.cpp`, `sequence_folding.cpp` and the dispatch units, `dense_index.cpp`, `sequence_index.cpp`, `shapes_index.cpp` and `geospatial_index.cpp`.

`USEARCH_PUNNED_LIBRARIES` and `USEARCH_PUNNED_OBJECTS` hand all of them to `usearch_shared`, `usearch_static` and `usearch_test_c`, and the static archive holds the yyjson, NumKong and ForkUnion objects too, so a binding links one library.
`USEARCH_DENSE_DTYPES` lists the dtypes every unit keeps variants of, `bf16`, `u1x8`, `i8` and `e4m3` by default, and each GPU class bundles their kernels in ladder order, so the list's own order never moves a bundle.
`USEARCH_SHAPES_DTYPES` keeps the `f16` or `f32` bundles of every kept shapes family, and Apple compiles shapes only while it keeps `f16`.
`USEARCH_SHAPES_METRICS` and `USEARCH_SEQUENCE_METRICS` pin every CPU variant to one kept metric, and with `USEARCH_GEOSPATIAL_RELATIONS` an empty list skips the modality's rows, its dispatch unit learning which GPU classes it holds through `USEARCH_TARGET_BASIC_<VENDOR>_<CLASS>`.
Device discovery loads each class's probe, one empty kernel, so it reads no modality's bundles.
