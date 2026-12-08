# USearch for C

This is the C 99 interface every other binding wraps: the headers in `c/usearch/`, compiled into `libusearch_shared` and `libusearch_static`.
Building the library needs a C++23 compiler: GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, Xcode 26 or VS 2026; CUDA code needs nvcc 13.5.
Building from source needs CMake 4.3, or 4.4 with CUDA, which `pip install cmake` provides where the system package is older.
Calling it takes any C99 compiler.
It exposes all four modalities, each served by the engine in RAM, on NVMe and on NVIDIA, AMD and Apple GPUs, short of geospatial sets and `f32` shapes on Apple, once a build compiles their members, as [Installation](#installation) explains; `-D USEARCH_BUILD_STUB=1` adds a brute-force stand-in under the same names.

## Installation

Build both libraries from a checkout, where `USEARCH_BUILD_LIBRARIES` adds them to the default targets:

```sh
cmake -B build_release -D CMAKE_BUILD_TYPE=Release -D USEARCH_BUILD_LIBRARIES=1 && cmake --build build_release --config Release
```

That leaves both libraries in `build_release/`, holding the default selection; precompiled ones ship on the [releases page](https://github.com/unum-cloud/USearch/releases).
The default selection compiles the `bf16`, `u1x8`, `i8` and `e4m3` dense types and leaves sequences, shapes and geospatial sets out, so their verbs answer `usearch_status_unsupported_k` until a build names their members.
Five lists name them, each reported at runtime as a mask by its query:

- `USEARCH_DENSE_DTYPES`, through `usearch_dense_dtypes_compiled`;
- `USEARCH_SHAPES_METRICS`, through `usearch_shapes_metrics_compiled`;
- `USEARCH_SHAPES_DTYPES`, `f16` and `f32` by default, through `usearch_shapes_dtypes_compiled`;
- `USEARCH_SEQUENCE_METRICS`, through `usearch_sequence_metrics_compiled`;
- `USEARCH_GEOSPATIAL_RELATIONS`, through `usearch_geospatial_relations_compiled`.

Adding `-D USEARCH_SEQUENCE_METRICS="utf8-containment;dna-overlap"` to the configure line compiles two sequence metrics, and the `release` preset compiles every member.

Put `c/` on the include path, or `include/` once installed, where the C headers sit beside the C++ ones, and link either library.
One header, `usearch/usearch.h`, pulls in every modality: `dense_index.h`, `sequence_index.h`, `shapes_index.h` and `geospatial_index.h`.
`ctest --test-dir build_release -R usearch_test_c` runs the smoke test in `c/test.c`.

`-D USEARCH_INSTALL=1` adds the CMake package and a `.pc` file, and `cpack` then archives the preview SDK.
It holds both stripped libraries, the C headers, the C++ wrappers in `cpp/usearch/`, the package, the `.pc` and the license.
A top-level build installs by default; `-D USEARCH_INSTALL_HEADER=1` adds the engine headers of `include/usearch/`.

```sh
cmake -B build_release -D CMAKE_BUILD_TYPE=Release -D USEARCH_BUILD_LIBRARIES=1 -D USEARCH_INSTALL=1
cmake --build build_release --config Release
cpack --config build_release/CPackConfig.cmake # usearch-<version>-<platform>-sdk.tar.gz, a ZIP on Windows
```

Consumers link `usearch::shared` or `usearch::static` after `find_package(usearch)`, `usearch::abi` for the C headers alone, and `usearch::cpp` for the C++ wrappers, or go through `pkg-config --cflags --libs usearch`.
`find_package(usearch REQUIRED COMPONENTS header)` asks for the header-only engine, `usearch::header`, finding the installed NumKong, StringZilla, ForkUnion, SmashTable and yyjson it includes, and fails where it was not installed.

`-D USEARCH_BUILD_STUB=1` adds a brute-force stand-in under the same library names in `build_release/stub/`.
It answers every verb of every modality by exhaustive scan with the C++ standard library alone, so a binding links and runs its suite in seconds without building the engine.
Its search is exact, its traversal statistics are invented, and its checkpoints are its own memory image, readable by nothing else.

## Quickstart

Every verb takes one argument struct, initialized by designator, so every field left out keeps its default.
Every struct opens in the same order: the handle, `executor`, `outcome`, then `completion`; inputs follow, then outputs and the `arena` they land in, then knobs, and last `progress` and `stats`.
Structs hold no size or version field, so they grow source-compatibly only, and the major version changes whenever one does.

```c
#include <stdio.h>           // For printing.
#include <usearch/usearch.h> // For the win 🚀

int main(void) {
    usearch_outcome_t outcome = {0};
    usearch_executor_t executor = NULL;
    usearch_arena_t arena = NULL;
    usearch_dense_index_t index = NULL;
    usearch_key_t keys[2] = {{.bytes[15] = 1}, {.bytes[15] = 2}};
    float vectors[2][128] = {{0}};
    usearch_matches_view_t matches = {0};

    // Threads live in the executor, the data lives in the index, and outputs land in the arena.
    usearch_executor_for_ram(&(usearch_executor_for_ram_t) {.executor = &executor, .outcome = &outcome});
    if (outcome.status != usearch_status_success_k) goto cleanup;
    usearch_arena_init(&(usearch_arena_init_t) {.arena = &arena, .executor = executor, .outcome = &outcome});
    if (outcome.status != usearch_status_success_k) goto cleanup;
    usearch_dense_init_ram(&(usearch_dense_init_ram_t) {.index = &index,
                                                        .outcome = &outcome,
                                                        .metric = usearch_dense_metric_angular_k,
                                                        .quantization = usearch_scalar_bf16_k,
                                                        .dimensions = 128});
    if (outcome.status != usearch_status_success_k) goto cleanup;

    // Populate:
    usearch_dense_insert(
        &(usearch_dense_insert_t) {.index = index,
                                   .executor = executor,
                                   .outcome = &outcome,
                                   .count = 2,
                                   .keys = {keys, sizeof(usearch_key_t)},
                                   .vectors = {vectors, sizeof(vectors[0]), 128, usearch_scalar_f32_k}});
    if (outcome.status != usearch_status_success_k) goto cleanup;

    // Search one query; a zero stride would repeat it across a larger `count`.
    usearch_dense_search(&(usearch_dense_search_t) {.index = index,
                                                    .executor = executor,
                                                    .outcome = &outcome,
                                                    .count = 1,
                                                    .queries = {vectors[0], 0, 128, usearch_scalar_f32_k},
                                                    .matches = &matches,
                                                    .arena = arena,
                                                    .wanted = 10});
    if (outcome.status != usearch_status_success_k) goto cleanup;
    printf("Found %zu matches\n", matches.counts[0]);

cleanup:
    if (outcome.message) fprintf(stderr, "%s: %s\n", usearch_status_name(outcome.status), outcome.message);
    usearch_dense_free(index);
    usearch_arena_free(arena);
    usearch_executor_free(executor);
    return outcome.status == usearch_status_success_k ? 0 : 1;
}
```

Every call here blocks, so its outcome is final by the time it returns.

## Receivers & Deferred Calls

Every call reports through its `outcome` and names its `completion` in the same struct, so no verb has a second, asynchronous twin.
`usearch_completion_blocking_k`, the default, returns with the final status stored and every output readable.
`usearch_completion_deferred_k` returns once submitted, as an io_uring entry does, and the call finishes on its executor.
A thread pool, a GPU stream or a remote server can serve the same verbs without changing a call site.

Submission copies the argument struct, but everything it points to must stay allocated and unchanged until the outcome is final.
One call holds an executor at a time, so calls overlap by running on different executors, each with its own outcome and arena:

```c
usearch_matches_view_t matches[2];
usearch_outcome_t outcomes[2] = {{0}};
for (size_t shard = 0; shard != 2; ++shard)
    usearch_dense_search(&(usearch_dense_search_t) {
        .index = shards[shard],
        .executor = executors[shard],
        .outcome = &outcomes[shard],
        .completion = usearch_completion_deferred_k,
        .count = 32,
        .queries = {queries, 128 * sizeof(float), 128, usearch_scalar_f32_k},
        .matches = &matches[shard],
        .arena = arenas[shard],
        .wanted = 10});
while (usearch_outcome_status(&outcomes[0]) == usearch_status_deferred_k ||
       usearch_outcome_status(&outcomes[1]) == usearch_status_deferred_k)
    do_other_work(); // polling alone finishes both
```

The status reads `usearch_status_deferred_k` until the call is final, even for a call refused at submission.
Then the library stores the message and the final status with release ordering, and touches nothing the struct names after that.
The caller reads it with acquire ordering: `usearch_outcome_status` polls and `usearch_outcome_wait` blocks on an atomic wait, both returning the status.
Those two are the only safe readers of a deferred outcome, since the status word is atomic only by their contract.
Never wait on a call's own outcome from inside its progress handler or predicate, since the call finishes only after they return.
A call ends in one order: its arena and the counts of the handles it names, then the pool, then the executor, then the message and the status.
So a caller that reads success may resubmit on the same executor or free a handle at once.

A call submitted while another holds the executor finishes at once with `usearch_status_contended_k`, and nothing queues, so submitting never allocates.
Every `*_free` waits until each executor call naming its handle has ended, so a handle may be dropped at any moment, though never from a callback of a call naming it.
Frees return nothing and cannot fail, so free children before their parents: cursors, streams and plans before their index, and arenas before their executor.
`usearch_dense_close` and its sequence, shapes and geospatial twins return nothing: they wait out the calls running on the index, then release everything it holds at once, leaving a small shell that answers every later call on the index, and on its cursors, plans and streams, with `usearch_status_uninitialized_k`.
While a plan opened on the index is open, the release waits for that plan's finish, which frees it.
Never close or free an index from a callback of a call naming it, as either would wait on that call.
Close exists for languages that share references, where the last owner is unknown; C, C++ and Rust may call the free alone, which closes first when no close ran.
The handles a reshard's lists name are the exception: each must outlive the call and, with a plan, the plan's finish.
Waits, drains and frees only wait: none of them runs another thread's call.

## Where Calls Run

The submitting thread is the thread that calls the C verb.
A call that runs inline runs its sequential host steps on the submitting thread, joins its parallel host steps, waits for any device work, and returns with the call final.
A deferred call on a RAM or NVMe executor is handed to the pool: the submitting thread copies the arguments, and the pool's first worker runs the sequential steps, forks and joins each parallel step across the pool, and finishes the call, one call per executor at a time.
Progress handlers and predicates of a call handed to the pool therefore run on the pool's threads.
A call without an executor, or any call in a build without OS threads, runs inline.
On a VRAM executor the submitting thread runs the sequential host steps and submits the device work; a verb whose documentation says its stream finishes it returns before the device finishes, and its completion callback publishes the final outcome, while every other VRAM verb waits for its device and returns with the call final.
Together these let one manager thread in `int main()` overlap a RAM, an NVMe and a VRAM executor: it submits a deferred call to each and polls their outcomes.

## Executors

An executor owns the threads or device streams that run calls, the traversal scratch they walk with, and the pinned bounce buffer staging passes through.
One executor serves any number of indexes, of any quantization and metric, since its scratch is sized from geometry, grown to the widest asked of it, and kept between calls.
A VRAM executor's `scratch_limit` caps each stream's run, which every call's walk scratch and outputs carve from, and a call needing more reports `usearch_status_out_of_memory_k`.
A RAM or NVMe executor's `scratch_limit` caps each thread's scratch the same way, and zero takes 1 GiB per thread rather than letting it grow unbounded.
One call holds an executor at a time, while a handle admits any number of concurrent callers: the executor serializes, never the index.

```c
int32_t const sockets[2] = {0, 1};
usearch_executor_for_ram(&(usearch_executor_for_ram_t) {.executor = &executor,
                                                        .outcome = &outcome,
                                                        .ram = {sockets, 2}, // NUMA nodes whose cores it spawns on
                                                        .threads = 0});      // zero takes 7/8 of those cores
```

Threads interleave across the named domains, so a half-size executor takes half of every socket rather than all of one, and the default stops at 7/8 of the cores it spawns on, those near the one domain it names or the whole machine, because full occupancy starves ordered publication.
`usearch_executor_for_vram` opens one non-blocking stream per device and destroys it with the executor, or adopts the caller's `streams`, a CUDA or HIP stream becoming the executor's and a Metal queue retained, and `usearch_executor_for_nvme` spawns one thread per submission ring.
An executor's kind must match the residency of every handle it drives, and a mismatch reports `usearch_status_device_k`.

A `NULL` executor is accepted by every verb and runs the call on the caller's own thread, final when it returns whatever its `completion`, which suits size lookups and other short calls.
The exception is a VRAM verb that takes an arena: that arena must be a GPU arena on the index's first device, and it serves only calls on the executor that made it.
A second call on a held executor finishes `usearch_status_contended_k`, so callers wanting real parallelism give each thread its own executor.
`usearch_executor_drain` waits until no call holds the executor, then sets its threads' mood until the next call: `usearch_mood_parked_k`, the default, lets idle threads sleep in the kernel, `usearch_mood_spinning_k` keeps them hot.
The drain holds the executor as a call would until it returns, so a call submitted meanwhile finishes `usearch_status_contended_k`.
A blocking verb called from inside a progress handler or predicate of a call on the same executor reports `usearch_status_contended_k`, and so does a drain on the thread running that call's body; a drain from any other of its threads would wait on itself.
`usearch_executor_free` waits out the call holding the executor before it releases the threads.
A VRAM executor shares its streams with other libraries: `usearch_executor_stream` names the native stream at a position, `usearch_executor_accepts` checks that a consumer's stream sits on the same device, and `usearch_executor_follow` queues a wait for a foreign event or stream, so the next call reads a producer's memory once it is written, without the host waiting.

## Arenas

Every output whose length scales with the call lands in an arena: the matches of a search, every vector stored under one key, every pair a sparse product scored, a monolith, a cursor's batch.
An arena is memory the library allocates and the caller passes to call after call, each of which rewinds it and writes views into it, growing only when the new outputs outsize everything it held.
An executor makes it where it computes, and a `NULL` executor makes host pages for calls on the calling thread; an arena never outlives the executor that made it, and one made without an executor lives until it is freed.
Nothing is allocated until a call writes into it, and it keeps its high-water mark, so a steady loop allocates once.
Only fixed-size reports, such as stats, descriptions and `written` counts, stay fields the caller points at.
Arenas keep the interface at one verb per operation, never a twin per output style.

```c
usearch_arena_t arena = NULL;
usearch_arena_init(&(usearch_arena_init_t) {.arena = &arena, .executor = executor, .outcome = &outcome});
for (size_t i = 0; i != 2; ++i) {
    usearch_rows_view_t rows = {0};
    size_t rows_count = 0;
    usearch_dense_get(&(usearch_dense_get_t) {.index = index,
                                              .executor = executor,
                                              .outcome = &outcome,
                                              .key = keys[i],
                                              .vectors = &rows,
                                              .written = &rows_count,
                                              .arena = arena,
                                              .outputs_scalar = usearch_scalar_f32_k});
    if (outcome.status != usearch_status_success_k) break;
    // `rows.data` holds `rows_count` vectors `rows.stride` bytes apart,
    // valid until the next call given `arena`
}
usearch_arena_free(arena);
```

Any verb may reuse any arena of its residency, so a search and a get can share one, as long as the first call's views are not read after the second starts.
To keep one call's outputs alive past the next, pass the next call another arena.
An arena serves one call at a time: a call holds it until just before its final status, and a second call naming it meanwhile finishes `usearch_status_contended_k`.
A `NULL` arena, or inputs pointing into the arena a call is about to rewind, refuse with `usearch_status_invalid_argument_k`, and a call that fails leaves its outputs `NULL`.
A GPU arena grows, fills and frees on the first stream of the executor that made it, so it serves only calls on that executor, and any other executor, `NULL` included, is refused with `usearch_status_device_k`.
Free every arena before the executor that made it.

## Keys

A `usearch_key_t` is sixteen opaque bytes, enough for a UUID, a content hash, or a 64-bit integer with room to spare, and spelled canonically as a lowercase dashed UUID.
Integer identities sit big-endian in the last bytes with the rest zeroed, which is how the other bindings convert integers:

```c
usearch_key_t key_of(uint64_t value) {
    usearch_key_t key = {{0}};
    for (unsigned byte = 0; byte != 8; ++byte) key.bytes[15 - byte] = (uint8_t)(value >> (byte * 8));
    return key;
}
```

Keys need not be unique: an index admits up to its `values_per_key` entries under one key, unbounded by default, and the count verbs report how many a key holds.
A batch passes its keys as a `usearch_keys_view_t`, a pointer and a byte stride, where a zero stride repeats the first key for every row.

## Errors

The library never logs or aborts: every failure is a status in the call's `usearch_outcome_t`, with a static message naming what broke, a library invariant or a rule of the call, else the status's own name.
Messages are never freed, and are `NULL` exactly on success.
`usearch_status_name` spells a status as its lowercase dashed name, like `invalid-argument`, and `usearch_status_from_name` reads one back.
The statuses worth branching on:

- `usearch_status_unsupported_k`: the verb is declared but this residency or build does not implement it, so no retry can help.
- `usearch_status_read_only_k`: a mutating verb on a viewed handle.
- `usearch_status_contended_k`: refused rather than waited for, like an executor or an arena serving another call, an insertion meeting a refinement, absorption or clear of its index, or a second VRAM insertion beside the first.
- `usearch_status_cancelled_k`: a progress handler stopped the call, which published nothing.
- `usearch_status_device_k`: an executor, arena or handle on another residency or device than the call needs, or a GPU arena named with another executor than the one that made it.
- `usearch_status_invalid_argument_k`: a required pointer left `NULL`, inputs inside the arena the call rewinds, a name no table spells.

The set describes the project's failures, not only this library's exits, so a binding validating before the call reports what the library would have.
We aim for no `NULL` that switches behaviour, no bitmask that mixes unrelated options, and no field that repeats what another already says.

## Residency

An index lives in RAM, VRAM or on NVMe, and every lifecycle verb names its action and its residency instead of taking a tag a residency might not support:

- `init` starts empty and mutable: `usearch_dense_init_ram`, `usearch_dense_init_vram`.
- `load` copies a checkpoint in: `usearch_dense_load_ram`, `usearch_dense_load_vram`, and their `_buffer` forms; `usearch_dense_load_nvme` opens a manifest in place as a writable handle.
- `view` serves one in place, read-only: `usearch_dense_view_ram`, `usearch_dense_view_nvme`.

The options name where an index lives, never who walks it.
`usearch_ram_options_t` names NUMA nodes, one shard per node, so a dual-socket box gets two graphs whose walks stay local; payload blocks claim huge pages where a pool is provisioned.
`usearch_vram_options_t` names device ordinals, one shard per device and never a replica, so an index outgrowing them fails rather than paging to the host.
Every RAM and VRAM init or load takes a `shard_capacity` beside them, the entries one shard may hold, zero meaning the 32-bit ID space: an insertion past it opens another generation of shards on the same nodes or devices, and only the newest generation takes insertions.
`usearch_nvme_options_t` names paths: a filesystem path selects a kernel I/O engine, a transport identifier like `trtype:PCIe traddr:0000:5e:00.0` selects SPDK in a `-D USEARCH_WITH_LINUX_SPDK=1` build, and a FUSE mount over a bucket reads as an ordinary path.

Memory follows residency: an index keeps its payload where its lifecycle verb put it, an executor keeps its scratch next to its threads or devices, and an arena lives where the executor that created it computes.
So outputs come back in RAM from a RAM executor and in VRAM from a VRAM executor, and moving them elsewhere is the caller's own copy.
The caller allocates every buffer a call reads or writes, and frees it after the call is final: no allocator callback crosses the interface, because large systems hold too many kinds of memory for one ABI to describe them all.

Every dense verb is exported for every residency, and the engine answers what a residency lacks with `usearch_status_unsupported_k`:

- RAM answers every verb but `usearch_dense_view_ram` and `usearch_dense_search_stream_init`, and exact scans serve `multiply` and `attend` too.
- VRAM answers insertion, refinement, resharding, counting, `get`, search, `multiply`, `maxsim`, attention and the serialization family, `save_buffer` included, while cursors answer `usearch_status_unsupported_k`, as [GPUs](#gpus) explains.
  NVIDIA devices answer exact scans, while AMD and Apple ones refuse them with `usearch_status_unsupported_k`.
  Apple's Metal answers attention `usearch_status_unsupported_k` too, since its kernels cannot call the caller's value lookup.
  A sequence, shape or geospatial VRAM index answers `save_buffer` with `usearch_status_unsupported_k` for now, and those modalities load from memory into RAM alone, through `load_ram_buffer`.
- NVMe answers every read verb as RAM does, `sample` and `health` included.
  A view refuses every mutating verb with `usearch_status_read_only_k`, and refuses `save` and `save_buffer`, since it already is its checkpoint.
  A handle `usearch_dense_load_nvme` opened answers `refine` and `reshard`, each writing new parts beside the old ones: the manifest is replaced durably to name them, and searches read the old parts until then.
  It answers every other mutating verb, `save` included, with `usearch_status_unsupported_k`, and holds an advisory lock on the manifest until it is freed.

### GPUs

A VRAM index lives on the devices its `vram` options name, one shard per device, and a VRAM executor drives it through the non-blocking stream it opens on each device and destroys with itself.
Passing your own in `streams`, one per device and never a default stream, has the executor adopt them instead: a CUDA or HIP stream becomes the executor's, which synchronizes and destroys it when freed, a Metal command queue on Apple is retained, and a refused creation leaves every stream yours.
A call without an executor runs on each device's null legacy stream:

```c
int32_t const device = 0;
usearch_executor_t gpu = NULL;
usearch_executor_for_vram(&(usearch_executor_for_vram_t) {.executor = &gpu, .outcome = &outcome, .vram = {&device, 1}});

usearch_dense_index_t index = NULL;
usearch_dense_init_vram(&(usearch_dense_init_vram_t) {.index = &index,
                                                      .outcome = &outcome,
                                                      .metric = usearch_dense_metric_inner_k,
                                                      .quantization = usearch_scalar_bf16_k,
                                                      .dimensions = 1024,
                                                      .vram = {&device, 1}});
usearch_dense_reserve(&(usearch_dense_reserve_t) {
    .index = index, .executor = gpu, .outcome = &outcome, .capacity = 1000000});
```

The library classifies every pointer it is given through the driver, so inputs may live anywhere:
rows already on the device are read in place, pinned host rows upload directly, and only pageable host rows pass through the executor's pinned bounce buffer.
Pin the rows you upload often, and the bounce disappears:

```c
float* rows = NULL;
cudaHostAlloc((void**)&rows, 4096 * 1024 * sizeof(float), cudaHostAllocDefault);
// ... fill 4096 rows ...
usearch_dense_insert(&(usearch_dense_insert_t) {.index = index,
                                                .executor = gpu,
                                                .outcome = &outcome,
                                                .count = 4096,
                                                .keys = {row_keys, sizeof(usearch_key_t)},
                                                .vectors = {rows, 1024 * sizeof(float), 1024, usearch_scalar_f32_k}});
```

An arena lives where the executor that created it computes, so on a VRAM executor every output an arena holds is __device memory__.
Feed it straight into your next kernel, or bring it back yourself, into the layout you want.
Here the packed rows `get` returns land in a pinned host table with a wider row pitch, in one strided copy:

```c
usearch_rows_view_t rows_on_device = {0};
size_t rows_count = 0;
usearch_arena_t arena = NULL;
usearch_arena_init(&(usearch_arena_init_t) {.arena = &arena, .executor = gpu, .outcome = &outcome});
usearch_dense_get(&(usearch_dense_get_t) {.index = index,
                                          .executor = gpu,
                                          .outcome = &outcome,
                                          .key = row_keys[0],
                                          .vectors = &rows_on_device,
                                          .written = &rows_count,
                                          .arena = arena,
                                          .outputs_scalar = usearch_scalar_f32_k});

size_t const table_pitch = 1280 * sizeof(float);
float* table = NULL;
cudaHostAlloc((void**)&table, rows_count* table_pitch, cudaHostAllocDefault);
cudaMemcpy2DAsync(table, table_pitch, rows_on_device.data, rows_on_device.stride, rows_on_device.stride, rows_count,
                  cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
usearch_arena_free(arena);
```

A search's matches land in its arena too, so on a VRAM executor they are device memory: every shard ranks its own entries and the first device merges those rankings into the arena, so on NVIDIA and AMD no match crosses through the host, while on Apple the host merges them in the unified memory both share.
A device that runs out of memory for an arena reports `usearch_status_out_of_memory_k` rather than falling back to the host, so where an output lands never depends on how full a device is.
Free a device arena once your own device work on its outputs has finished, and before the executor that made it.

## Serialization

Checkpoints ride the SafeGraphs interchange format, and the path's extension picks the layout: a `.safegraphs` path is one monolith of every shard, a `.safegraphs.json` path is a manifest beside one monolith per shard.
Loading reads the content, never the extension, so either form loads into any shard count, part `p` loading into shard `p` modulo the shard count.

```c
usearch_bytes_view_t path = {(uint8_t const*)"index.safegraphs", 16};
usearch_dense_save(&(usearch_dense_save_t) {.index = index, .executor = executor, .outcome = &outcome, .path = path});

usearch_dense_index_t copy = NULL, mapped = NULL;
usearch_dense_load_ram(&(usearch_dense_load_ram_t) {
    .index = &copy, .executor = executor, .outcome = &outcome, .path = path});
usearch_dense_view_ram(&(usearch_dense_view_ram_t) {.index = &mapped, .outcome = &outcome, .path = path});
```

A loaded index is a mutable copy, while a viewed one serves the file in place through a memory mapping and refuses every mutating verb with `usearch_status_read_only_k`.
The engine's RAM shards cannot serve a mapping yet, so it answers `usearch_dense_view_ram` with `usearch_status_unsupported_k`, while `usearch_dense_view_nvme` serves checkpoints in place today.
A cancelled or failed save leaves a file without its header or parts without a manifest, which every reader rejects and the caller removes, and a cancelled or failed load creates no handle.
A checkpoint's geometry and metric can be read without loading it:

```c
usearch_dense_metadata_t metadata = {0};
usearch_dense_metadata_read(&(usearch_dense_metadata_read_t) {
    .executor = executor, .outcome = &outcome, .path = path, .metadata = &metadata});
```

An index can also be saved into memory as one monolith of every shard, which loads into any shard count.
The bytes land in an arena, so the call needs no size estimate upfront:

```c
usearch_bytes_view_t monolith = {0};
usearch_dense_save_buffer(&(usearch_dense_save_buffer_t) {
    .index = index, .executor = executor, .outcome = &outcome, .monolith = &monolith, .arena = arena});
usearch_dense_load_ram_buffer(&(usearch_dense_load_ram_buffer_t) {
    .index = &copy, .executor = executor, .outcome = &outcome, .buffer = monolith});
```

## Dense Indexes

A dense index holds fixed-width vectors under one metric, with the `dimensions`, `quantization`, `connectivity` and `values_per_key` its constructor froze.

### Rows & Scalars

A batch of rows is a `usearch_rows_view_t`: a base pointer, a byte stride, the values per row, and the scalar kind they hold, converted on the way in where it differs from storage.
A zero stride repeats the first row, as in BLAS, and the call's `count` alone is the batch axis.
Vectors are quantized on insertion into the index's `quantization`, from `f64` down to `i8`, `u8`, the four 8- and 6-bit floats `e5m2`, `e4m3`, `e3m2` and `e2m3`, and packed 4- and 1-bit integers.
The library compiles the storage types `USEARCH_DENSE_DTYPES` lists of `bf16`, `u1x8`, `i8`, `e4m3`, `f16`, `u8`, `e5m2`, `i4x2`, `u4x2`, `e3m2` and `e2m3`, and refuses the rest with `usearch_status_unsupported_k`.
The precompiled binaries and a default CMake build hold `bf16`, `u1x8`, `i8` and `e4m3`, and `usearch_dense_dtypes_compiled` reports the set as a mask.

USearch comes pre-packaged with NumKong, bringing SIMD-accelerated distance kernels for x86, Arm, RISC-V and GPUs.
The dense metric kinds are:

- `usearch_dense_metric_inner_k` - Inner Product distance, $1 - \sum_i a_i b_i$, unnormalized and scale-sensitive.
- `usearch_dense_metric_angular_k` - Cosine distance, $1 - \frac{\sum_i a_i b_i}{\sqrt{\sum_i a_i^2} \sqrt{\sum_i b_i^2}}$, in $[0, 2]$ and blind to magnitude.
- `usearch_dense_metric_euclidean_k` - Euclidean distance, $\sqrt{\sum_i (a_i - b_i)^2}$, zero only for identical vectors.
- `usearch_dense_metric_hamming_k` - Hamming distance, $\sum_i a_i \oplus b_i$, over `usearch_scalar_u1x8_k` bit sets.
- `usearch_dense_metric_jaccard_k` - Jaccard distance, $\frac{\sum_i a_i \oplus b_i}{\sum_i a_i \lor b_i}$, in $[0, 1]$, over `usearch_scalar_u1x8_k` bit sets.

`usearch_scalar_name`, `usearch_dense_metric_name` and their `_from_name` inverses spell these sets the way every binding parses them; an inverse writes through its out-parameter and refuses a name it does not know with `usearch_status_invalid_argument_k`, leaving the output as it was.

### Search

A search writes a `usearch_matches_view_t` into its arena: `columns` packed columns for each of its `count` queries, query `i` holding `counts[i]` matches from `keys[i * columns]` and `scores[i * columns]` on, nearest first.
`wanted` bounds the columns, the "k" in "kANN".
The graph's `connectivity` is frozen when the index is created, while the `expansion_factor`, the breadth of the candidates a walk explores, is chosen per call.
Higher expansion values buy recall at the cost of latency; zero derives a default from the connectivity.

```c
usearch_traversal_stats_t stats = {0};
usearch_dense_search(&(usearch_dense_search_t) {.index = index,
                                                .executor = executor,
                                                .outcome = &outcome,
                                                .count = 1,
                                                .queries = {query, 0, 128, usearch_scalar_f32_k},
                                                .matches = &matches,
                                                .arena = arena,
                                                .wanted = 10,
                                                .expansion_factor = 128,
                                                .stats = &stats});
```

`.traversal = usearch_traversal_scan_k` scores every published entry instead of walking, the exact ground truth a walk approximates, on RAM, NVMe and NVIDIA VRAM.
AMD and Apple VRAM handles refuse scans with `usearch_status_unsupported_k`.
Every verb that walks the graph fills the optional `stats` with the members it visited, the distances it computed, and its restarts, a connectivity health signal rather than a cost.

### Filtered Search

Sometimes you may want to cross-reference search results against some external database or filter them by some criteria.
In most engines, you'd have to manually perform paging requests, successively filtering the results.
In USearch you can pass a predicate to the search, which is applied during graph traversal.

```c
void admits_tenant(usearch_key_t const* keys, usearch_admission_t* admissions, size_t count, void* state) {
    for (size_t i = 0; i != count; ++i)
        admissions[i] = keys[i].bytes[0] == *(uint8_t const*)state ? usearch_admit_k : usearch_reject_k;
}

uint8_t tenant = 7;
usearch_dense_search(&(usearch_dense_search_t) {.index = index,
                                                .executor = executor,
                                                .outcome = &outcome,
                                                .count = 1,
                                                .queries = {query, 0, 128, usearch_scalar_f32_k},
                                                .matches = &matches,
                                                .arena = arena,
                                                .wanted = 10,
                                                .predicate = {admits_tenant, &tenant}});
```

The predicate judges a batch of candidates per call, a quad of them at a time during a walk, so a handler backed by an external store answers each batch in one round trip.

Rejected entries still route the walk, so recall holds at low selectivity, and the predicate judges every scored candidate, concurrently on the executor's threads, so it must be fast and tolerate that.
An exact scan asks it only about entries closer than the worst match a query already holds, which makes the scan the fallback for predicates too selective for a walk to cross.
A host predicate cannot narrow a device walk, so a VRAM search with one reports `usearch_status_unsupported_k`.

Long calls take a `usearch_progress_t`: a handler, which is also the only way to stop one, its state, and how many reports it hears:

```c
usearch_continuation_t stop_when_asked(size_t completed, size_t total, void* state) {
    return *(int const*)state ? usearch_cancel_k : usearch_continue_k;
}

int stop = 0;
usearch_dense_search(&(usearch_dense_search_t) {
    .index = index, .executor = executor, .outcome = &outcome, .count = 1000000, .queries = queries,
    .wanted = 10, .arena = arena, .matches = &matches, .progress = {stop_when_asked, &stop, 20}});
```

Counts are in whatever units the verb consumes, entries for an insertion, queries for a search, shards for a checkpoint, and the handler is never called concurrently or after the call is final.
A call reports at most `steps` times, the last at completion, and zero steps derive to ten.
A batch verb hands its engine one slice per step, and a call without a handler runs as one slice, since every engine bounds its own scratch.
A stopped call reports `usearch_status_cancelled_k` and leaves its outputs `NULL`.
An insertion claims every entry before its first report, so its handler only reports, and all its entries publish at once.

### Retrieval and Streaming

`usearch_dense_get` writes every vector stored under one key into an arena, shard by shard and in insertion order within each, as the [Arenas](#arenas) example shows; an absent key leaves `vectors->data` as a null pointer.
A cursor walks the graph, every entry in storage order or breadth-first from `starts`, its keys and, when asked, each entry's `links` copied into an arena batch by batch:

```c
usearch_dense_cursor_t cursor = NULL;
usearch_dense_cursor_init(&(usearch_dense_cursor_init_t) {.index = index, .outcome = &outcome, .cursor = &cursor});
usearch_keys_view_t batch = {0};
for (size_t written = 1; written != 0 && outcome.status == usearch_status_success_k;)
    usearch_dense_cursor_next(&(usearch_dense_cursor_next_t) {.index = index,
                                                              .executor = executor,
                                                              .outcome = &outcome,
                                                              .cursor = cursor,
                                                              .keys = &batch,
                                                              .written = &written,
                                                              .arena = arena,
                                                              .wanted = 1024});
usearch_dense_cursor_free(cursor);
```

Each shard's publication watermark is read as the walk enters it, so an entry once passed is never revisited, while a later shard may hold entries published after the walk began.
Opened at `starts`, a cursor yields their own entries first, in the order given, then breadth-first the entries they link to, each entry once, so the first entries pulled hold the starts' immediate links.
`links` is a `usearch_keys_tape_view_t`, entry `i` spanning `offsets[i]` up to `offsets[i+1]`, and the vectors themselves come from `usearch_dense_get`.

When a predicate is selective enough that no `wanted` can be guessed upfront, a search stream keeps pulling matches in distance order:

```c
usearch_dense_search_stream_t stream = NULL;
usearch_dense_search_stream_init(&(usearch_dense_search_stream_init_t) {
    .stream = &stream, .index = index, .outcome = &outcome, .query = {query, 0, 128, usearch_scalar_f32_k}});
do {
    usearch_dense_search_stream_next(&(usearch_dense_search_stream_next_t) {.index = index,
                                                                            .executor = executor,
                                                                            .outcome = &outcome,
                                                                            .stream = stream,
                                                                            .matches = &matches,
                                                                            .arena = arena,
                                                                            .wanted = 10});
    // ... keep the matches that pass, and stop once enough did ...
} while (outcome.status == usearch_status_success_k && matches.counts[0] != 0);
usearch_dense_search_stream_free(stream);
```

No residency implements streams yet, so `usearch_dense_search_stream_init` answers `usearch_status_unsupported_k` today.
A stream keeps the walk's state between pulls, never a thread, so any number of them may stay open on one executor.
Cursors and streams keep no hold on the index either: every pull passes the index it was opened on, any other is refused with `usearch_status_invalid_argument_k`, and an overlapping pull reports `usearch_status_contended_k`.

### Refinement

`usearch_dense_refine` makes every stored entry findable: each call runs one round of phases, a `"health"` check without a distance, a `"heal"` of the islands it names, a `"hubs"` draw, a `"gather"` that streams every stored entry past the hubs into the neighborhood of its nearest one, and a `"restitch"` of each neighborhood in one core's cache, then a closing health check.
A round never shrinks what a search reaches, sizes everything from the graph and the cache of the cores it runs on, and closes with a verdict: improved while it changed some entry's links, converged once it changes none, stalled when full entries leave no slot to lower anything that stands, and stopped when the caller stopped it, while a report no round filled reads none.
Every residency runs the same round: RAM on the executor's cores, NVIDIA, AMD and Apple GPUs on their devices, and a loaded NVMe index one part at a time, in RAM when the part fits `refine.memory_limit` and streamed from the drives when it does not.
A cheap insertion pass followed by rounds reaches a better graph in less total time than one expensive pass, so `expansion_factor` stays narrow in `usearch_dense_insert`, and no option tunes a round.
Re-stitching is idempotent and claims no identity, so a cancelled round leaves the graph correct and merely less improved, never with fewer entries reached, and answers `usearch_status_cancelled_k`.
A caller repeats rounds until one answers other than improved, and never picks a change rate:

```c
usearch_refine_report_t report = {0};
do {
    usearch_dense_refine(&(usearch_dense_refine_t) {.index = index,
                                                    .executor = executor,
                                                    .outcome = &outcome,
                                                    .report = &report});
} while (outcome.status == usearch_status_success_k && report.verdict == usearch_refine_improved_k);
```

Searches may run throughout on a RAM handle, while a VRAM handle rewrites neighbors in place and admits no overlapping search.
Insertions never overlap a refinement: one running refuses it with `usearch_status_contended_k`, one arriving meanwhile is refused the same way and lands nothing, and so on VRAM is a save, which holds the handle the same way for its own duration.
Nothing waits, so a service schedules refinements between its insertion bursts and retries a refused call.

Without a plan the index keeps nothing of a stopped round.
Each long verb has a plan type of its own, `usearch_dense_refine_plan_t` here and `usearch_dense_reshard_plan_t` for [resharding](#resharding), and takes it with an optional `phase` output: a null `plan` runs to the end, a `NULL` pointee opens a plan that a cancel leaves live, and a live plan continues where the cancel came, or starts the next round from the same root once the last one ended.
`phase` is a `usearch_phase_progress_t`: the `usearch_phase_t` the call stopped in, or `usearch_phase_done_k` once its round ended, with that phase's ordinal and the units it completed of its total.
`usearch_phase_name` spells a phase as the list above does, and `usearch_phase_from_name` reads the spelling back.
`usearch_dense_refine_plan_finish` closes the round in hand, reports it and frees the plan, whatever it answers.
The index refuses insertions and saves while a plan lives, on every residency, and each call and the finish name the index and executor the plan was opened with, both of which must outlive the finish.
A `plan` without an executor, a live plan given another index or executor, and a finish of a `NULL` plan answer `usearch_status_invalid_argument_k`.
Here a handler stops each call at a deadline, and the loop resumes the round until one answers other than improved:

```c
usearch_dense_refine_plan_t plan = NULL;
usearch_phase_progress_t phase = {0};
usearch_refine_report_t report = {0};
do {
    usearch_dense_refine(&(usearch_dense_refine_t) {.index = index,
                                                    .executor = executor,
                                                    .outcome = &outcome,
                                                    .report = &report,
                                                    .progress = {stop_at_deadline, &deadline},
                                                    .plan = &plan,
                                                    .phase = &phase});
    if (outcome.status == usearch_status_cancelled_k)
        printf("Stopped in %s at %zu of %zu\n", usearch_phase_name(phase.phase), phase.completed, phase.total);
} while (outcome.status == usearch_status_cancelled_k ||
         (outcome.status == usearch_status_success_k && report.verdict == usearch_refine_improved_k));
usearch_dense_refine_plan_finish(&(usearch_dense_refine_plan_finish_t) {.index = index,
                                                                        .executor = executor,
                                                                        .outcome = &outcome,
                                                                        .plan = plan,
                                                                        .report = &report});
```

Sequences, shapes and geospatial indexes resume the same way through `usearch_<modality>_refine_plan_t` and `usearch_<modality>_reshard_plan_t`, each closed by its own `_plan_finish`.
There is no verb that describes a plan, and `usearch_dense_insert` takes none, since its plan cannot be abandoned once rows are placed.

### Resharding

`usearch_dense_reshard` moves the entries of `sources` into `targets`, keeping their links rather than re-inserting their vectors, then runs a round on every target that took entries.
The two lists cover every layout change:

- Gathering names several sources and one target, itself a source or empty.
  Each other source lands all-or-nothing, its shards appending to the target's with their edges rebased, so at most one source's entries are ever held twice.
- Cutting names one source and several empty targets, one graph-local part each.
  The part roots are drawn from `seed`, each part grows breadth-first over the links capped at an equal share, and part `p` of shard `s` lands in shard `s` of target `p`, its edges into other parts dropped.
- Gathering then cutting names several sources and several empty targets, none of them a source.
  Every other source gathers into the first with no round, and the first is then cut as one source would be.
- Recutting names one handle as its only source and target.
  On RAM its shards pack largest first, each into the first shard with room under `shard_capacity`, so many small shard generations pack into as few shards as fit, and the shard a bin keeps stays resident with its IDs.

No walk links a moved entry in: each target's round heals what arrived as an island into the root's component without a distance and re-stitches the neighborhoods it shares with the entries already there, so any number of sources costs one round per target.
Every handle is checked and held before the first entry moves, so a refusal moves nothing, and every handle stays the caller's: a source the targets do not name ends empty and live, for `usearch_dense_free` to free.

```c
usearch_dense_index_t const parts[3] = {index, built_on_socket_1, built_on_socket_2};
usearch_dense_reshard(&(usearch_dense_reshard_t) {.sources_count = 3,
                                                  .sources = parts,
                                                  .targets_count = 1,
                                                  .targets = &index,
                                                  .executor = executor,
                                                  .outcome = &outcome});
// The two other parts are empty now, and still the caller's to free.
```

Readers of a RAM target keep searching throughout, while a VRAM target rewrites its neighbors in place and admits no overlapping search, as refinement does.
An insertion into any handle named is refused with `usearch_status_contended_k` while the call or its plan holds it.
A loaded NVMe index writes new parts beside its manifests: a gather writes the target's parts and the sources' into new ones, a cut divides every part by ID into one contiguous range per target, and a recut repacks the parts into as few as address their entries.
Each part that took entries runs one streamed round, and only then is every manifest replaced, so a failure or a cancel before it leaves every handle serving its own.
The stand-in partitions by brute force.

The handler reports and cancels the closing rounds alone, never a move, and a cancel answers `usearch_status_cancelled_k` with every entry moved.
With a `usearch_dense_reshard_plan_t` in `plan`, a cancel leaves the plan live, the next call moves what is still pending and continues the rounds, `phase` names where each call stopped, and `usearch_dense_reshard_plan_finish` closes it.
The plan owns its lists and placement, so a live one never reads the call's, and its finish names only the executor it was opened with.
Every handle the lists name must outlive the call and, with a plan, the plan's finish.

A reshard refuses before anything moves, in every family:

- `usearch_status_invalid_argument_k`: no sources or no targets, a `NULL` list or slot, a handle named twice within one list, a `plan` without an executor, a live plan opened with another executor, or a finish of a `NULL` plan.
- `usearch_status_read_only_k`: an NVMe view.
- `usearch_status_config_mismatch_k`: a handle unlike the first source in residency, scalar, class, metric or geometry, a target that is neither a source nor empty, a source cut into targets that include it, a placement of another residency than the handles', or a class ceiling resolving to another variant than the handles'.
- `usearch_status_unsupported_k`: named memory domains, devices or paths, which would place shards anew; on RAM a shard past `shard_capacity`, which would have to be cut first; on VRAM any `shard_capacity`, which its moves cannot honour.
- `usearch_status_contended_k`: an insertion in flight on a handle named, or on VRAM a save of one.

Sequences, shapes and geospatial indexes reshard through `usearch_<modality>_reshard` with the same lists and refusals, but without placements: a handle of one shard has nothing to recut, so one handle as its only source and target answers `usearch_status_unsupported_k`.

### Sparse Multiplication

`usearch_dense_multiply` is an approximate $A \times B^T$ in the shape of BLAS `?GEMM`, with the indexed rows as $B$, reporting every pair the walks scored rather than only the nearest.
The output pattern is whatever the walk touched, so its cost is roughly `count × expansion × connectivity × dimensions`, sublinear in the indexed entries, and the pairs it never reaches are the low and negative dots.
Only the walks learn how many pairs there are, so keys, products and Apache Arrow offsets land in the arena as one ragged output:

```c
usearch_matches_tape_view_t products = {0};
size_t required = 0;
usearch_dense_multiply(&(usearch_dense_multiply_t) {.index = index,
                                                    .executor = executor,
                                                    .outcome = &outcome,
                                                    .count = m,
                                                    .left = {left_rows, 128 * sizeof(float), 128, usearch_scalar_f32_k},
                                                    .products = &products,
                                                    .required = &required,
                                                    .arena = arena,
                                                    .wanted = 256});
for (size_t row = 0; row != m; ++row)
    for (size_t pair = products.offsets[row]; pair != products.offsets[row + 1]; ++pair)
        accumulate(row, products.keys[pair], products.scores[pair]);
```

Pairs arrive in traversal order without duplicates, a non-zero `wanted` keeps each left row's first pairs, and `required` reports how many there were before the cut.
The linear-algebra verbs run on `usearch_dense_metric_inner_k` alone, since products and softmaxes need logits rather than distances, and any other kind refuses with `usearch_status_config_mismatch_k`.

### Late Interaction

`usearch_dense_maxsim` is ColBERT scoring, and it is what `values_per_key` above one is for: a document is one key holding its token rows, and its score sums each query row's best match among them.
The graph stays over individual tokens, so no set-to-set metric is evaluated during the walk, and documents need not share a row count.
Queries share one `rows_per_query`, or `query_offsets` gives each its own run of rows:

```c
usearch_matches_tape_view_t documents = {0};
size_t written = 0;
usearch_dense_maxsim(&(usearch_dense_maxsim_t) {
    .index = index,
    .executor = executor,
    .outcome = &outcome,
    .count = 4,
    .queries = {query_tokens, 128 * sizeof(float), 128, usearch_scalar_f32_k},
    .rows_per_query = 32,
    .matches = &documents,
    .written = &written,
    .arena = arena,
    .wanted = 10});
```

Query `i` spans `documents.offsets[i]` up to `documents.offsets[i+1]`, largest first, and `written` counts every query's documents on the host, even when the arena lives in VRAM.
The walks only nominate keys, and every entry of a nominated key is scored, so a walk may miss a key but never scores one short, and widening the expansion narrows what it misses.

### Attention

`usearch_dense_attend` folds Flash Attention's online softmax over the keys each walk scores, with the graph replacing the sweep over key tiles and no top-k cut, so the tail the walk scores brings the result toward exact attention.
One index holds one layer's one key-value head, row `t * head_count + h` is head `h` of token `t`, and the `head_count` query heads of grouped-query attention share one walk per token.
The index stores no values, so `value_lookup` resolves the keys of every scored batch to rows as wide as the keys, in the index's own scalar kind:

```c
void value_rows_of(void* state, usearch_key_t const* keys, size_t count, usearch_scalar_t scalar, size_t columns,
                   void const** rows) {
    for (size_t i = 0; i != count; ++i) rows[i] = find_value_row(state, keys[i]); // a NULL row refuses the call
}

usearch_dense_softmax_state_t carry[64 * 8];
usearch_rows_view_t attended = {0};
usearch_dense_attend(&(usearch_dense_attend_t) {.index = index,
                                                .executor = executor,
                                                .outcome = &outcome,
                                                .count = 64 * 8,
                                                .queries = {query_rows, 128 * 2, 128, usearch_scalar_bf16_k},
                                                .head_count = 8,
                                                .value_lookup = value_rows_of,
                                                .value_lookup_state = &values,
                                                .carry = carry,
                                                .outputs = &attended,
                                                .arena = arena});
```

On RAM `value_lookup` is a host function, and on VRAM a `__device__` one whose address comes from `cudaMemcpyFromSymbol` on NVIDIA or `hipMemcpyFromSymbol` on AMD; passing the wrong kind is undefined, never refused.
`carry` holds each row's running maximum and partition, which merges this branch with the recent window kept out of the index, attention sinks, or a second index of one context:
$m = \max(m_1, m_2)$, $a_i = l_i e^{m_i - m}$, $l = a_1 + a_2$, $o = (a_1 o_1 + a_2 o_2) / l$.
Attention never writes the graph, so it overlaps insertions freely, the publication watermark acting as the causal mask.

### Introspection

One call reports an index's frozen geometry and its current counters:

```c
usearch_dense_index_description_t description = {0};
usearch_dense_describe(&(usearch_dense_describe_t) {
    .index = index, .executor = executor, .outcome = &outcome, .description = &description});
printf("%zu of %zu entries, %zu bytes, %zu dimensions, class: %s\n", description.size, description.capacity,
       description.memory_usage, description.metadata.dimensions, usearch_cpu_class_name(description.cpu_class));
```

`usearch_dense_count` reports how many entries a key holds, as when a long document is split into chunks.
`usearch_dense_health` checks how much of the graph a search reaches, sweeping forward from as many landmarks as one search draws:

```c
usearch_reachability_t reachability = {0};
usearch_dense_health(&(usearch_dense_health_t) {
    .index = index, .executor = executor, .outcome = &outcome, .reachability = &reachability});
// `reachability.reachable` of `reachability.audited` entries are found by some search
```

`usearch_capabilities_compiled` and `usearch_capabilities_available` name the SIMD and GPU capabilities the library was built with and the machine offers, and `description.cpu_class` or `description.gpu_class` names the class an index dispatched to, which `usearch_cpu_class_name` and `usearch_gpu_class_name` spell.
`cpu_class_ceiling` on every RAM and NVMe call that creates an index or an executor caps that pick: dispatch takes the newest compiled class whose capabilities fit both the ceiling and what the CPU runs, so a class the CPU lacks narrows the pick rather than refusing it.
`gpu_class_ceiling` on every VRAM call that creates one caps the best class every named device loads, and a ceiling no named device loads answers `usearch_status_unsupported_k`.
`usearch_version` reports the linked library's version, which may differ from the `USEARCH_VERSION_MAJOR` family of macros the caller compiled against.

## Sequence Indexes

A sequence index searches proteins, DNA, RNA and UTF-8 text, in RAM, on NVMe or on GPUs.
Variable-length entries travel as Apache Arrow tapes, `usearch_tape_view_t`: the elements end to end, and `count + 1` offsets around them, 32-bit or 64-bit as its `layout` says, so sequences are bytes with byte offsets:

```c
usearch_sequence_index_t sequences = NULL;
usearch_sequence_init_ram(&(usearch_sequence_init_ram_t) {
    .index = &sequences,
    .outcome = &outcome,
    .metric = usearch_sequence_metric_utf8_containment_k});

char const tape[] = "kittensittingmitten";
uint64_t const offsets[4] = {0, 6, 13, 19};
usearch_key_t words[3] = {{.bytes[15] = 1}, {.bytes[15] = 2}, {.bytes[15] = 3}};
usearch_sequence_insert(&(usearch_sequence_insert_t) {.index = sequences,
                                                      .executor = executor,
                                                      .outcome = &outcome,
                                                      .count = 3,
                                                      .keys = {words, sizeof(usearch_key_t)},
                                                      .sequences = {.data = tape,
                                                                    .layout = usearch_tape_u64_k,
                                                                    .offsets = {.u64 = offsets},
                                                                    .scalar = usearch_scalar_u8_k}});

uint64_t const query_offsets[2] = {0, 6};
usearch_sequence_search(&(usearch_sequence_search_t) {.index = sequences,
                                                      .executor = executor,
                                                      .outcome = &outcome,
                                                      .count = 1,
                                                      .queries = {.data = "sitten",
                                                                  .layout = usearch_tape_u64_k,
                                                                  .offsets = {.u64 = query_offsets},
                                                                  .scalar = usearch_scalar_u8_k},
                                                      .matches = &matches,
                                                      .arena = arena,
                                                      .wanted = 3});
```

| Metric              | Sequences                  | Score                             |
| :------------------ | :------------------------- | :-------------------------------- |
| `protein_alignment` | proteins, BLOSUM62 classes | global alignment with linear gaps |
| `dna_overlap`       | DNA and RNA, both strands  | shifted overlap¹                  |
| `utf8_containment`  | UTF-8 text in any case     | missing windows²                  |

> ¹ Aligning one sequence sliding over the other, at the shift most windows vote for.
> ² The share of the query's distinct windows of 5 and 8 bytes the stored side lacks.

The metric names everything about the sequences, so there is no alphabet to pass; `costs`, 256×256 similarities between raw bytes and a gap, replaces a metric's own where it has them, and `utf8_containment` refuses any with `usearch_status_config_mismatch_k`.
Inputs are raw bytes, which the library folds itself, and a stored sequence reads back folded: packed class codes for proteins, one class code a byte for DNA, and case-folded UTF-8 for text.
A checkpoint records the classes and the costs, so loads and views take none.
Protein alignments and containments keep a sketch in front of every sequence, `sketch_bytes` long: zero on init takes 512, any other multiple of four is kept, the checkpoint records it, and a load or a view may name other bytes, every sketch then written afresh; `dna_overlap` keeps none and refuses any.
Builds link the graph by sketches, and every search walks twice on every residency: by the sketches first, then by the score from the nearest nodes that walk found, a neighbor list's worth, which `stats.seeding_distances` counts apart.
`search` takes `hints` from an earlier search on RAM, ahead of the sketch walk's nodes, as shapes do.
The verbs mirror the dense ones: `init_ram`, `init_vram`, `load_ram`, `load_vram`, `view_ram`, `reserve`, `clear`, `insert`, `refine`, `search` with a predicate, `get` writing tapes into an arena, `cursor_next` writing keys and their links, `reshard`, `save`, `metadata_read`, the `_buffer` forms of `load_ram`, `save` and `metadata_read`, and `describe`, while `count` also reports a key's total and largest byte lengths.
A key already holding `values_per_key` entries rejects the whole insertion with `usearch_status_overflow_k`.
The engine serves every kind in RAM, on NVMe and on NVIDIA, AMD and Apple GPUs, and answers `view_ram` with `usearch_status_unsupported_k`; `refine` and `reshard` serve every mutable index, while `sample`, `health` and cursors with `starts` and `links` serve RAM indexes and NVMe views.
The stand-in serves every score by a full scan over textbook kernels, aligns in quadratic time, and reports costed alignments as negated similarities.

## Shape Indexes

A shape index searches 3D point clouds of any size, like molecules, conformers and protein backbones, in RAM or VRAM.
Its tape is points end to end, `x`, `y` and `z` interleaved, with offsets that count points rather than scalars:

```c
usearch_shapes_index_t conformers = NULL;
usearch_shapes_init_ram(&(usearch_shapes_init_ram_t) {.index = &conformers,
                                                      .outcome = &outcome,
                                                      .metric = usearch_shapes_metric_wasserstein_procrustes_k,
                                                      .quantization = usearch_scalar_f16_k});

float const atoms[5][3] = {{0, 0, 0}, {1.1f, 0, 0}, {0, 0, 0}, {1.5f, 0, 0}, {0, 1.5f, 0}};
uint64_t const point_offsets[3] = {0, 2, 5}; // a 2-atom and a 3-atom entry
usearch_shapes_insert(&(usearch_shapes_insert_t) {.index = conformers,
                                                  .executor = executor,
                                                  .outcome = &outcome,
                                                  .count = 2,
                                                  .keys = {molecules, sizeof(usearch_key_t)},
                                                  .shapes = {.data = atoms,
                                                             .layout = usearch_tape_u64_k,
                                                             .offsets = {.u64 = point_offsets},
                                                             .scalar = usearch_scalar_f32_k}});
```

Keys need not be unique, so the conformers of one molecule share its key under a `values_per_key` bound:

```c
float const points[] = {
    0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,       // first conformer, 4 atoms
    0, 0, 0, 1, 0, 0, 0, 1.2f, 0, 0, 0, 0.9f, // second conformer of the same molecule
    0, 0, 0, 1, 1, 0, 2, 3, 0, 4, 5, 1,       // another molecule
};
uint64_t const offsets[] = {0, 4, 8, 12};
usearch_key_t const keys[] = {molecule, molecule, other_molecule};
usearch_tape_view_t const tape = {
    .data = points, .layout = usearch_tape_u64_k, .offsets = {.u64 = offsets}, .scalar = usearch_scalar_f32_k};

usearch_shapes_index_t index = NULL;
usearch_shapes_init_ram(&(usearch_shapes_init_ram_t) {.index = &index,
                                                      .outcome = &outcome,
                                                      .metric = usearch_shapes_metric_wasserstein_procrustes_k,
                                                      .quantization = usearch_scalar_f16_k,
                                                      .values_per_key = 64});
usearch_shapes_insert(&(usearch_shapes_insert_t) {.index = index,
                                                  .executor = executor,
                                                  .outcome = &outcome,
                                                  .count = 3,
                                                  .keys = {keys, sizeof(usearch_key_t)},
                                                  .shapes = tape});
usearch_shapes_refine(&(usearch_shapes_refine_t) {.index = index, .executor = executor, .outcome = &outcome});

usearch_matches_view_t matches = {0};
usearch_shapes_search(&(usearch_shapes_search_t) {.index = index,
                                                  .executor = executor,
                                                  .outcome = &outcome,
                                                  .count = 1,
                                                  .queries = tape, // the first conformer, as `count` is one
                                                  .matches = &matches,
                                                  .arena = arena,
                                                  .wanted = 10});
```

Insert cheaply and spend the wide `expansion_factor` on `usearch_shapes_refine`, which pays most here, where one comparison scores a whole shape against another.
A cancelled `usearch_shapes_refine` leaves the graph correct and the next call starts over.
To run under a time budget and continue where a cancel stopped, pass `usearch_shapes_refine` a `usearch_shapes_refine_plan_t` in `plan`, read where it stopped from `phase`, and close it with `usearch_shapes_refine_plan_finish`.
Searches continue throughout, while insertions and saves wait until the plan finishes.

Chamfer and Hausdorff pair every point with its nearest partner after aligning the principal axes under all eight sign flips, keeping the best.
Wasserstein-Procrustes pairs points by an exact transport plan, alternated with the best rotation or reflection.
Gromov-Wasserstein compares each side's internal distances.
These four are invariant to rotation, reflection, translation and point order.
Warping-Procrustes pairs the points of two ordered chains along a monotone path, alternated with the best proper rotation; the fit preserves handedness and anchors both ends.
`protein-superposition` and `rna-superposition` score one minus the TM-score of ordered C-alpha backbones and C3' traces, telling mirror images and reversed chains apart.
A non-zero `points` freezes the count, rejecting insertions of any other with `usearch_status_shape_mismatch_k`.
The verbs are the sequence ones, where `get` converts to an `outputs_scalar` and returns each shape in its inserted pose, and `count` reports a key's total and largest point counts.
The engine serves all seven kinds in RAM and on NVMe over `f16` or `f32` points, refusing other quantizations and `view_ram` with `usearch_status_unsupported_k`, and all seven on NVIDIA, AMD and Apple GPUs, where Apple stores `f16` points alone; `sample`, `health` and cursors with `starts` and `links` serve RAM indexes and NVMe views.
The stand-in scores Chamfer and Hausdorff in the frame the points arrive in, refuses the transport and ordered kinds and quantizations other than `f16` and `f32` with `usearch_status_unsupported_k`, and refuses every VRAM verb with `usearch_status_device_k`.

## Geospatial Indexes

A geospatial index searches observations on and above the Earth, like photos, video frames, drone footage and sensor fixes, in RAM, on NVMe or on NVIDIA and AMD GPUs.
Each entry is one `usearch_geospatial_observation_t` of eleven doubles in natural units: latitude and longitude in WGS-84 degrees, altitude in metres above the ellipsoid, the horizontal accuracy, the heading, pitch, heading accuracy and field of view of the device's view cone, how far it saw, and the first and last Unix second it covers.
A device that recorded nothing for a field leaves it NaN, never zero, and each NaN only widens the tests that read it: an unknown accuracy counts as exact, an unknown view as looking everywhere, an unknown time as always.
A key may hold several observations, up to the `values_per_key` its creation froze, like a camera's frames or a vehicle's fixes:

```c
#include <math.h> // `NAN` - a field no device recorded

usearch_geospatial_index_t places = NULL;
usearch_geospatial_init_ram(&(usearch_geospatial_init_ram_t) {.index = &places, .outcome = &outcome});

usearch_geospatial_observation_t const stops[3] = {
    // latitude, longitude, altitude, accuracy, heading, pitch, heading accuracy, field, range, begin, end
    {51.5308, -0.1238, NAN, 5, NAN, NAN, NAN, NAN, NAN, NAN, NAN},
    {51.5320, -0.1233, NAN, 5, NAN, NAN, NAN, NAN, NAN, NAN, NAN},
    {51.5033, -0.1196, NAN, 5, NAN, NAN, NAN, NAN, NAN, NAN, NAN},
};
usearch_geospatial_insert(&(usearch_geospatial_insert_t) {.index = places,
                                                          .executor = executor,
                                                          .outcome = &outcome,
                                                          .count = 3,
                                                          .keys = {stop_keys, sizeof(usearch_key_t)},
                                                          .observations = stops});
```

`usearch_geospatial_within` reports every entry a `relation` admits inside the `tolerance`, however many there turn out to be, as one tape per query in the arena:

```c
usearch_geospatial_observation_t const station = {51.5308, -0.1238, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN};
usearch_matches_tape_view_t nearby = {0}; // `nearby.offsets[1]` entries, their chords in metres
usearch_geospatial_within(&(usearch_geospatial_within_t) {.index = places,
                                                          .executor = executor,
                                                          .outcome = &outcome,
                                                          .count = 1,
                                                          .queries = &station,
                                                          .relation = usearch_geospatial_relation_near_k,
                                                          .tolerance = {.metres = 500},
                                                          .matches = &nearby,
                                                          .arena = arena});
```

`usearch_geospatial_search` ranks the `wanted` nearest entries of each query the relation admits instead, where a zero radius ranks by distance alone.
Every score is the chord between the two positions in metres, altitude included, which ranks as the great-circle arc does.
`near_k` admits entries within the radius widened by three standard deviations of both positions' accuracies combined.
`visible_k` also needs a clear line of sight over the handle's `terrain`, and a handle without one refuses it.
`sees_k` needs the entry's view cone to hold the query, which cameras see this place, and `seen_k` the query's cone to hold the entry, what this camera sees; both clear the terrain too when the handle has one.
The tolerance's `seconds` widen the query's interval on both ends, and a query without a time matches entries of any time.
The terrain is a north-up grid of heights above the ellipsoid, read in place or filled on demand by a callback; a checkpoint never holds it, so every load and view names it again, and a GPU index takes only heights read in place.
The remaining verbs are the shapes ones, where `get` returns observations within the stored rounding, centimetres and milliseconds among them, `count` reports a key's entries, and `sample` places its draws at their Earth-fixed positions.
The engine serves every relation in RAM, on NVMe and on NVIDIA and AMD GPUs, answering `view_ram` and Apple GPUs with `usearch_status_unsupported_k`; `sample`, `health` and cursors with `starts` and `links` serve RAM indexes and NVMe views.
The stand-in scans every entry exactly, keeps the doubles inserted, refuses every terrain and so `visible_k`, and refuses every VRAM verb with `usearch_status_device_k`.

## Left Unbound

- __Batched admission.__
  The predicate is one call per key; the span-admission form exists only in the C++ layer, since a C callback per candidate batch would cost more than it amortizes.
- __Custom metrics.__
  A metric of your own, over payloads of your own, belongs to the C++ baseline tier, whose index takes any batched metric you write; see the [templates guide](../include/usearch/README.md#writing-metrics).

## Design

- __This is the C ABI itself.__
  Every name is the one `c/usearch/` declares: a verb `usearch_dense_<verb>` takes a `usearch_dense_<verb>_t`, and closed sets are C enums with name tables, never strings.
- __The completion chooses, the verb stays.__
  A `NULL` executor runs a verb on the calling thread, an executor with the default completion blocks on it, and `usearch_completion_deferred_k` submits it, all with the same argument struct.
- __Deferred calls report through the same outcome.__
  `usearch_outcome_status` polls and `usearch_outcome_wait` blocks, both with the acquire ordering the final store pairs with.
- __No life of its own.__
  Threads live only in executors, and a deferred call is handed only to its executor's pool; every `*_free` waits for the calls naming its handle first.
- __Arenas belong to the caller and are reused, never shared.__
  Every output whose length scales with the call lands in an arena the caller passes; each call rewinds it, so the previous call's views go stale the moment the next one starts.
- __Nothing costs anything until it is used.__
  Submitting a call allocates nothing, and an arena allocates only when a call writes into it.
- __One shape for every call.__
  Each verb takes one struct set by designator, so a call names only what it changes and the struct grows without breaking source.
- __Failures are statuses.__
  The library never logs or aborts, and a dense verb a residency lacks answers `usearch_status_unsupported_k` rather than missing from the build.
