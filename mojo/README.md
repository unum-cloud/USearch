# USearch for Mojo

The Mojo package binds the C ABI in `c/usearch/`, opening the engine's shared library with `dlopen` rather than linking it, so a consumer builds with no linker flags of its own.
It exposes dense, sequence, shape and geospatial indexes.

## Installation

The package needs Mojo 1.3, through pixi, on Linux x86-64, Linux AArch64 or macOS on Apple silicon.
On Linux it needs glibc 2.39 or newer, the first conda-forge sysroot whose kernel headers hold the `io_uring` flags the NVMe engine sets.
Let Pixi build the package from source, with no channel to add and no linker flag to pass; the engine arrives as its run dependency, in the environment prefix `mojo build` bakes as runpath.

```toml
[workspace]
preview = ["pixi-build"]

[dependencies]
usearch_mojo = { git = "https://github.com/unum-cloud/USearch", subdirectory = "mojo", tag = "v3.0.0-rc.1" }
```

From a checkout, `pixi run test` builds the engine through the tree's own CMake and runs `mojo/test.mojo` against it.
Building the engine needs a C++23 compiler: GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, or Xcode 26, and CMake 4.3.
On Linux the environment pins a glibc 2.34 sysroot, which the MAX runtime `mojo build` links against needs.

## Quickstart

Open the library, build an angular `bf16` index in RAM, insert two vectors, and search for the first of them on an executor:

```mojo
from usearch import Arena, DenseIndex, DenseMetric, DenseOptions, Executor, Key, Library, Residency, RowsView, ScalarKind

def main() raises:
    var library = Library()
    var options = DenseOptions(3, DenseMetric.ANGULAR, ScalarKind.BF16)  # the defaults, spelled out
    var index = DenseIndex.init_ram(library, options)                    # one shard on every NUMA node
    index.reserve(1_000)

    var keys = [Key(integer=42), Key(integer=43)]
    var vectors = [Float32(0.2), 0.6, 0.4, Float32(0.1), 0.3, 0.9]
    index.insert(keys, RowsView.of(vectors, 3))  # on the calling thread

    var executor = Executor.for_ram(library, threads=4)
    var arena = Arena(executor, Residency.RAM)
    var query = [Float32(0.2), 0.6, 0.4]
    var matches = index.on(executor).search(RowsView.of(query, 3), 10, arena)  # the same verb, on an executor
    print(matches.key(0, 0), matches.distance(0, 0))  # 00000000-0000-0000-0000-00000000002a 0.0
```

An index owns entries; an `Executor` owns the threads or streams a call runs on; an `Arena` owns the outputs a call writes.
`Library()` opens the engine once, and every handle created through it keeps it mapped.

## Dense Indexes

`DenseOptions` freezes an index's geometry: its dimensions, metric, quantization, connectivity and `values_per_key`, angular over `BF16` vectors unless told otherwise, with every zeroed optional field derived.
`DenseMetric` names `INNER`, `ANGULAR`, `EUCLIDEAN`, `HAMMING` and `JACCARD`; the last two read vectors as `ScalarKind.U1X8` bit sets and refuse any other quantization.
Insertions and searches overlap freely on one handle: a search never writes to the graph, and an insertion publishes an entry only once it is reachable.
`multiply` and `maxsim` treat the index as a sparse operand, folding their arithmetic into the walk instead of materializing a match list, and need logits rather than distances, so they run on `DenseMetric.INNER` alone and refuse other metrics with `Status.CONFIG_MISMATCH`.

### Rows & DTypes

Every verb is a batch over strided rows, so a memory-mapped dataset reaches the index with no reshape and no copy, and a single vector is a one-row view.
A `RowsView` views a caller-owned run as rows of equal width, and it is the shape every batch argument takes.
`RowsView.of` derives the row count and the byte pitch from a packed run, and the scalar kind from its element type.

```mojo
var vectors = RowsView.of(embeddings, 768)  # Float32 elements, so ScalarKind.F32
```

The library converts on ingest and on export, so the scalar kind of the input is independent of the index's own quantization, and a `Float32` query searches an `I8` index without a conversion pass of your own.
Sub-byte kinds count logical dimensions rather than bytes and name their kind explicitly, so 128 dimensions of `U1X8` occupy sixteen bytes per row:

```mojo
var packed = List[UInt8](unsafe_uninit_length=rows * 16)  # filled before the call
var bits = RowsView.of[kind=ScalarKind.U1X8](packed, 128)
```

A dataset whose rows are padded to a wider pitch builds the view field by field, with its own `stride` in bytes.

### Search

Every verb with optional knobs takes a config named after its C argument structure, such as `DenseInsertConfig`, `DenseSearchConfig` or `DenseMultiplyConfig`, where every field left out derives what the C interface derives.
So the bare call takes none, and naming a field reaches a knob:

```mojo
var stats = DenseTraversalStats()
_ = index.on(executor).search(queries, 10, arena, DenseSearchConfig(expansion_factor=128, stats=Pointer(to=stats)))
print(stats.computed_distances, "distances computed")
```

A `stats` slot is overwritten whole by every call it is passed to, so a reused one reads the last call's figures rather than a running total.

A search answers `Matches`: a queries-by-`wanted` grid of keys, the distances paired with them, and one match count per query, all written into the arena.
`query_keys` and `query_distances` view one query's results, nearest first, trimmed to the count that query reported:

```mojo
var matches = index.search(queries, 10, arena)
for query in range(len(matches)):
    for rank in range(len(matches.query_keys(query))):
        print(query, matches.key(query, rank), matches.distance(query, rank))
```

The breadth of the candidates rides each call as `expansion_factor` rather than the handle, so a recall sweep runs against one immutable index with no mutation between points.
`DenseSearchConfig(traversal=Traversal.SCAN)` scores every entry instead of walking, on RAM and NVMe handles, which gives that sweep its exact ground truth.

### Filtered Search

A `predicate` in the `DenseSearchConfig` admits only the keys it approves, while non-matching entries still route the traversal, so recall does not collapse at low selectivity.
`PredicateArguments.each` compiles a Mojo function judging one key into a cheap handler, asked as candidates are scored, against a state it reads through a pointer, and keeps that state alive until the search is final:

```mojo
def owned_by(key: Key, tenant: Pointer[UInt64, ImmAnyOrigin]) -> Bool:
    return key.as_integer().value() >> 32 == tenant[]

var tenant = UInt64(7)
var predicate = PredicateArguments.each[owned_by](Pointer(to=tenant))
var admitted = index.search(queries, 10, arena, DenseSearchConfig(predicate=predicate))
```

`PredicateArguments.batch` compiles a function writing one `Admission` per key of a batch, asked once per round about every candidate it gathered unless passed `PredicateCost.CHEAP`.
A `usearch_predicate_callback_t` compiled in C installs unchanged through the same struct.

The predicate runs on the executor's threads together, so it must be safe for concurrent use.
A `progress` knob on the configs of the long verbs hears how far a call has come, and a handler installed by `ProgressArguments.of` stops it by answering `Continuation.CANCEL`.
An insertion's handler reports but never cancels, so an `insert` batch stays all-or-nothing: every fallible step runs before the first entry is claimed, and a rejected batch publishes no entry.
Handlers that return a value run in the CI matrix on Linux x86-64, Linux AArch64 and macOS.

### Retrieval and Streaming

`get` exports every entry stored under one key, one row per entry in insertion order, as `DenseVectors`, whose every row is exactly `columns()` values wide, as the engine reported them, however far apart the engine laid the rows.

```mojo
var stored = index.get[DType.float32](Key(integer=42), arena)                # empty when the key is absent
var signs = index.get[DType.uint8, ScalarKind.U1X8](Key(integer=42), arena)  # packed bits, as bytes
```

`DType` names no e4m3, e5m2, u1x8 or i4, so the scalar kind beside the element type names those, read as the bytes the element type holds.

A cursor walks the contents, writing each batch in the arena; `next_keys` walks the key column alone, and `next_links` lands the keys each entry links to beside it, while the vectors come from `get`.
Without start keys it yields every entry as stored; `cursor(starts)` yields the starts' own entries first, then the entries those link to breadth-first, each once.

```mojo
var cursor = index.cursor()
while True:
    var batch = cursor.on(executor).next_links(1024, arena)  # each pull names its executor; empty once exhausted
    if len(batch) == 0:
        break
    print(batch.key(0), len(batch.links(0)))
```

A search stream is a resumable best-first traversal, so callers that post-filter aggressively pull until satisfied instead of guessing "k" upfront.
No residency of the engine implements the stream yet, so it answers `Status.UNSUPPORTED`.

```mojo
var stream = index.on(executor).search_stream(RowsView.of(query, 768))
while True:
    var pulled = stream.next(16, arena)  # one query of Matches, empty once drained
    if len(pulled.query_keys(0)) == 0:
        break
```

A cursor opens on the index alone and keeps no executor: a pull on it runs on the calling thread, and one through `cursor.on(executor)` blocks on that executor.
Streams open on the blocking receivers, the index and `index.on(executor)`, and every pull blocks.
A cursor views its index and a stream its index and executor, so neither can be released while the walk lives, and a drained one answers an empty view rather than raising.

### Sampling

`sample` draws keys around `focus`, or across the whole index, each hanging from a shown or earlier draw and placed in three dimensions beside the `shown` keys already on screen, so a view grows one connected sample as it zooms.
Equal seeds, shown keys and focus draw equally, and a larger `wanted` draws a superset.

```mojo
var config = DenseSampleConfig(shown=shown, shown_coordinates=places, focus=near, seed=42)
var draws = index.on(executor).sample(256, arena, config)
var keys = draws.keys()
var entry_ordinals = draws.entry_ordinals()
var parents = draws.parents()
var coordinates = draws.coordinates()
```

### Refinement

`refine` re-runs the neighbor selection over entries already in the graph, returning a `DenseRefineReport`: the entries re-selected and changed, the islands found and reconnected, the neighborhoods re-stitched with the links added and dropped, the `verdict`, and the health checks opening the round and closing the heal.
A batch built at a low expansion factor reaches the quality of a slower build afterwards, and a `verdict` other than `RefineVerdict.IMPROVED` is what settled looks like:

```mojo
while index.on(executor).refine().verdict == RefineVerdict.IMPROVED:
    pass
```

A `DenseRefinePlan` made of an index and an executor, which it keeps alive as long as it is, makes the rounds resumable once passed through the config: the first refine opens it, a cancel from the progress handler leaves it live, the next refine continues where it stopped, and `refine_plan_finish` closes it, reopens the index and reports the whole plan.
Every call naming the plan names that index and executor too, a refused finish leaves it live for another try, and destroying an unfinished plan reopens its index.
A `PhaseProgress` slot receives where each call stopped, its `Phase` spelled by `library.phase_name`.

```mojo
var plan = DenseRefinePlan(index, executor)
var progress = PhaseProgress()
_ = index.on(executor).refine(DenseRefineConfig(plan=Pointer(to=plan), phase=Pointer(to=progress)))
var whole = index.on(executor).refine_plan_finish(plan)
```

### Resharding

`dense_reshard` moves the entries of its sources into its targets, keeping their links rather than re-inserting their vectors, then runs a round on every target that took entries and reports it as `refine` does.
Several sources into one target among them gather into it, one source into several empty targets cuts it into one graph-local part apiece, and one index as its only source and target recuts its own shards; a source the targets do not name ends empty and live.
Both lists are spans of one list of indexes, so an index can be a source and a target at once:

```mojo
var parts = List[DenseIndex]()
parts.append(index^)
parts.append(shard^)
var shards = Span(parts)
_ = dense_reshard(executor, parts, shards[0:1])  # gathers the shard into the index, leaving it empty
_ = dense_reshard(executor, shards[0:1], shards[0:1], DenseReshardConfig(ram=RAMOptions(), shard_capacity=10_000_000))
```

`dense_reshard_deferred` submits the same call and answers a `Deferred`, and a `DenseReshardPlan` made from the same sources, targets and executor resumes it as a refine plan does, closed by `dense_reshard_plan_finish` or `dense_reshard_plan_finish_deferred`.

### Sparse Multiplication

`multiply` is a sparse matrix product: every pair the walk scored for each left row, in traversal order, lands in an arena as one ragged run, with one more offset than left rows, as Apache Arrow lays a ragged batch out.

```mojo
var products = index.on(executor).multiply(left, arena, DenseMultiplyConfig(wanted=64))
var offsets = products.offsets()
for row in range(left_rows):
    print(row, Int(offsets[row + 1] - offsets[row]), "pairs")
```

### Late Interaction

`maxsim` is late interaction: every query row takes its best match within a key, and those maxima sum to that key's score.
A document is one key holding its token rows, which is what a `values_per_key` above one exists for, and the wanted count is over documents rather than rows.
The keys land as `multiply`'s pairs do, `query_keys(i)` and `query_scores(i)` holding query `i`'s, largest score first, and a zero `wanted` keeps every key a query scored.

```mojo
var documents = index.on(executor).maxsim(tokens, tokens_per_query, 10, arena)  # DenseProducts, as multiply answers
var offsets = documents.offsets()
for query in range(documents.queries):
    print(query, Int(offsets[query + 1] - offsets[query]), "documents")
```

### Introspection

Describe an index's size, memory and dispatched class, count a key, audit how much of the graph a search reaches, and print the library's version and kernels:

```mojo
var description = index.describe()
print(description.size, description.memory_usage, library.cpu_class_name(description.cpu_class))  # the class dispatch picked
print(index.count(Key(integer=42)))                                                               # entries sharing one key

var reachability = index.health()
print(reachability.reachable, "of", reachability.audited, "entries reachable")
print(library.version_name(), library.capabilities_available())
```

`health` measures how much of the graph a search reaches from the root; entries it misses stay unfound until a `refine` re-links them.
`library.dense_dtypes_compiled()`, `shapes_metrics_compiled()`, `shapes_dtypes_compiled()`, `sequence_metrics_compiled()` and `geospatial_relations_compiled()` are masks of the members the loaded build ships, bit `n` for the member of code `n`, and a member left out is refused with `UNSUPPORTED`.

## Sequence Indexes

A `SequenceIndex` searches proteins under alignment, DNA and RNA under shifted overlap, and UTF-8 text under window containment.
Its sequences cross as a `TapeView`, the Apache Arrow `Binary` layout of bytes end to end around one more offset than entries: a `TapeBuilder` packs separate entries, and `TapeView.of` wraps the two runs of an Arrow column as they are.

```mojo
var index = SequenceIndex.init_ram(library, SequenceOptions(SequenceMetric.UTF8_CONTAINMENT))
var words = TapeBuilder[DType.uint8]()
for word in ["The quick brown fox", "A lazy dog", "Pack my box"]:
    words.append(word)
index.insert([Key(integer=1), Key(integer=2), Key(integer=3)], words.view())

var query = TapeBuilder[DType.uint8]()
query.append("BROWN FOX")
var matches = index.search(query.view(), 1, arena)
print(matches.key(0, 0), matches.distance(0, 0))  # 1, whatever the case
```

The metric is `SequenceMetric.PROTEIN_ALIGNMENT`, `DNA_OVERLAP` or `UTF8_CONTAINMENT`, the default.
Each metric stores a sequence folded, so `get` returns the stored form rather than the inserted bytes: packed class codes for a protein, one class code a byte for DNA, and case-folded UTF-8 for text.
Optional `SequenceCosts` give 256 × 256 similarities between raw bytes and a gap cost in place of the metric's own, and a containment refuses them.
`SequenceOptions.sketch_bytes` sets the bytes of the sketch in front of each stored sequence, a multiple of four, where zero takes the metric's default of 512 for protein alignment and UTF-8 containment.
A DNA overlap keeps no sketch and refuses any.
Text folds its case inside the engine, so inputs are raw bytes and there is nothing to pack.
A checkpoint records the costs, so loads and views take none.
`get` writes a key's sequences into an arena as a `Tape`, and `count` reports a key's entries with their total and largest byte lengths.
The verbs come from `SequenceVerbs`, and the receivers, reports and plans work as the dense ones do: `refine` and `sequence_reshard` take a `SequenceRefinePlan` or a `SequenceReshardPlan` and answer a `DenseRefineReport`.

## Shape Indexes

A `ShapesIndex` searches 3D point clouds of any size, like molecules, conformers and protein backbones, invariant to rotation and translation, and the unordered kinds to reflection and point order too.
Its tape holds `x`, `y` and `z` of every point end to end, with offsets that count points, as an Arrow `List` column lays them out:

```mojo
var index = ShapesIndex.init_ram(library)  # Chamfer over f32 points
var clouds = TapeBuilder[DType.float32, 3]()
clouds.append([Float32(0), 0, 0, 1.1, 0, 0])
clouds.append([Float32(0), 0, 0, 1.5, 0, 0, 0, 1.5, 0])
index.insert([Key(integer=1), Key(integer=2)], clouds.view())

var probe = TapeBuilder[DType.float32, 3]()
probe.append([Float32(0), 0, 0, 1, 0, 0])
print(index.search(probe.view(), 1, arena).key(0, 0))  # 1
```

The metrics are Chamfer, Hausdorff, Gromov-Wasserstein, Wasserstein-Procrustes and Warping-Procrustes, over `F16` or `F32` storage, whatever scalar the points arrive in.
`PROTEIN_SUPERPOSITION` and `RNA_SUPERPOSITION` compare ordered backbones, tell mirror images and reversed chains apart.
A non-zero `points` in `ShapesOptions` freezes every shape's point count.
`get[DType.float32]` converts each shape to the scalar it is asked for and returns it in its inserted pose, and `count` reports a key's total and largest point counts.

## Geospatial Indexes

A `GeospatialIndex` searches observations on and above the Earth, like photos, video frames, drone footage and sensor fixes.
`GeospatialObservation` is the library's own eleven doubles, so a span of them crosses with no copy; a field no device recorded stays NaN, which only widens the tests that read it, and `GeospatialObservation(latitude, longitude)` leaves every other field that way:

```mojo
var index = GeospatialIndex.init_ram(library)
var stops = [
    GeospatialObservation(48.8566, 2.3522),
    GeospatialObservation(48.8656, 2.3522),  # a kilometre north
    GeospatialObservation(52.52, 13.405),
]
index.insert([Key(integer=1), Key(integer=2), Key(integer=3)], stops)

var origins = Span(stops)
var nearby = index.within(origins[0:1], 2000, arena)
print(len(nearby.query_keys(0)))  # 2: both Paris stops within two kilometres, in chord metres
```

`within` reports every entry the relation admits inside the radius, however many, while `search` ranks the `wanted` nearest, a zero `metres` ranking by distance alone.
The relation is a field of each call's config: `NEAR` widens the radius by both positions' accuracies, `SEES` and `SEEN` test the view cones, and `VISIBLE` tests a line of sight over the `GeospatialTerrain` the handle was built with, read in place whole by `GeospatialTerrain.of` or filled on demand by `GeospatialTerrain.filled`.
`get` returns a key's observations within the stored rounding.

## Keys

A key is 128 bits of opaque identity, rendered as a lowercase dashed UUID, and `Key(integer=42)` parks an integer in its low eight bytes.

```mojo
var key = Key(integer=42)
print(key)                       # 00000000-0000-0000-0000-00000000002a
print(key.as_integer().value())  # 42
```

The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#keys).

## Residency

Where the payload lives is the constructor's name, so a residency an index lacks has no constructor to call.
Each takes only the placement its own hardware has, and leaving it out derives one, except that a VRAM index names its devices.

```mojo
var domains = [Int32(0), Int32(1)]
var in_ram = DenseIndex.init_ram(library, options, RAMOptions.on(domains))  # one graph per socket
var devices = [Int32(0), Int32(1), Int32(2), Int32(3)]
var in_vram = DenseIndex.init_vram(library, options, VRAMOptions.on(devices))  # sharded, never replicated
var on_nvme = DenseIndex.view_nvme(Executor.for_nvme(library), "index.safegraphs", key_table_limit=1 << 30)
```

A nonzero `key_table_limit` holds a key table of up to that many bytes on the executor's memory domain; without one, `count`, `get`, `sample`, MaxSim and hinted searches answer `Status.UNSUPPORTED`.
`load_nvme` takes the same arguments and opens a manifest writable for `refine`.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#residency).

## Serialization

The path extension picks the layout: a `.safegraphs` path is one monolith, and a `.safegraphs.json` path is a manifest cataloging many.

```mojo
index.on(executor).save("index.safegraphs")
var restored = DenseIndex.load_ram(executor, "index.safegraphs")
var viewed = DenseIndex.view_ram(library, "index.safegraphs")     # read-only, served from the mapping
var metadata = dense_metadata_read(executor, "index.safegraphs")  # geometry without loading a shard

var monolith = index.save_buffer(arena)
var copied = DenseIndex.load_ram_buffer(executor, monolith.bytes())
```

The metadata holds only the four fields a checkpoint froze, so `values_per_key` and the placement stay yours to pass to the load.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#serialization).

## Receivers & Deferred Calls

The receiver chooses where a verb runs and how it completes, and the verb stays the same.
The index runs it on the calling thread, `index.on(executor)` blocks on an executor, and `index.deferred(executor)` submits it there and answers a `Deferred`:

```mojo
index.search(queries, 10, arena)                                # the calling thread
index.on(executor).search(queries, 10, arena)                   # blocking, holding the executor until it returns
var call = index.deferred(executor).search(queries, 10, arena)  # running now
other_work()
ref matches = call.wait()  # blocks until final, then reads the matches in place from your arena
```

`DenseIndexOn` and `DenseIndexDeferredOn` offer the same verbs with the same arguments, and the blocking verbs are written once, in the `DenseVerbs` trait both the index and `DenseIndexOn` conform to.
A `Deferred` keeps its outcome and outputs inline and never moves: the receiver builds it in your variable and submits it there, so it allocates nothing.
It uses the index, the executor, the arena and every input it was handed, which Mojo keeps alive for as long as the `Deferred` is.
`wait` answers the result or raises the failure, as many times as it is asked, and `status` reads the outcome without blocking.
Mojo destroys a value at its last use, and destroying an unfinished `Deferred` waits for it.
Inside an `async def`, `await call` answers the same, re-polling the status and yielding to Mojo's runtime while the call is pending; a task re-raises a failure as Mojo's own `Error`, which keeps the message but not the `status`:

```mojo
from std.runtime._asyncrt import create_raising_task  # Mojo's runtime entry point today

async def search_both(east: DenseIndex, west: DenseIndex, east_executor: Executor, west_executor: Executor,
                      queries: RowsView) raises -> Int:
    var east_arena = Arena(east_executor, Residency.RAM)  # shares east_executor until it is freed
    var west_arena = Arena(west_executor, Residency.RAM)
    var east_call = east.deferred(east_executor).search(queries, 10, east_arena)  # running now
    var west_call = west.deferred(west_executor).search(queries, 10, west_arena)
    ref east_matches = await east_call  # raises the call's failure
    ref west_matches = await west_call
    return merge(east_matches, west_matches)

var both = create_raising_task(search_both(east, west, east_executor, west_executor, queries))
print(both^.wait())  # drives the coroutine on the runtime
```

Mojo still calls async experimental and reaches its runtime through underscored modules, so `await` and this entry point move to a public runtime once Mojo stabilizes one.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#receivers--deferred-calls).

## Executors

An executor owns host threads or device streams, and `Executor(library)` owns nothing and runs every call handed it on the calling thread.
There is a constructor per C one, each taking every argument its own hardware has:

```mojo
var threads = Executor.for_ram(library, RAMOptions.on(domains), threads=8)  # zero takes 7/8 of the cores
var streams = Executor.for_vram(library, VRAMOptions.on(devices))             # one host thread, a stream per device
var rings = Executor.for_nvme(library, threads=4)                             # one submission ring per thread
var uring = Executor.for_nvme(library, threads=4, nvme_class=NVMEClass.LINUX_URING)  # io_uring or refused
threads.drain(Mood.SPINNING)                                                # waits out the holding call, then keeps spinning
```

`for_nvme` takes an `NVMEClass` to submit through, opened exactly or refused, while `NVMEClass.UNKNOWN` tries io_uring, then AIO, then blocking reads, and its `cpu_class_ceiling` caps the class its threads wait with, never an index.
`for_vram` takes positions in the listing `library.gpu_devices(devices)` fills, and `library.device_from_name("rocm:0")` reads one position from its vendor's name for the device.
Threads that genuinely overlap take one executor apiece, while index handles stay freely concurrent.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#executors).

## Arenas

Every output whose length only the call knows lands in an `Arena` you pass, and the verb answers a view over it without copying.
An arena of an executor names its residency, and `Arena(library)` makes host pages for the calling thread.
`Arena(executor, Residency.RAM)` makes host memory, page-locked for a GPU executor, whose calls copy their outputs there before they are final.
A result and every span of it name the arena, so Mojo frees it after the last read, a loop's included, and every arena and plan shares the executor it was made with, which the last of them frees.
`Residency.VRAM` leaves them on the device, and as every result is read in place as a host `Span`, reading one in CUDA or ROCm memory raises `Status.DEVICE`, while Apple's shared memory reads.

```mojo
var arena = Arena(executor, Residency.RAM)  # Arena(library) makes host pages for the calling thread
for position in range(len(batches)):
    var matches = index.on(executor).search(batches[position], 10, arena)  # rewinds: the last batch's matches are gone
    total += matches.distance(0, 0)

var found = Arena(executor, Residency.RAM)
var fetched = Arena(executor, Residency.RAM)  # two live results, two arenas
var hits = index.on(executor).search(query, 10, found)
for key in hits.query_keys(0):
    rerank(key, index.on(executor).get[DType.float32](key, fetched))
```

The arena is the verb's last required argument, before the optional config, on every receiver.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#arenas).

## Errors

Every fallible entry point raises `Error` and nothing else, since Mojo allows one error type per function.
An `Error` holds a `Status` shared with the C interface, so a fault this binding catches before the boundary reports the status the engine would have used:

```mojo
try:
    index.insert(keys, vectors)
except error:
    if error.status == Status.SHAPE_MISMATCH:
        pass      # the keys and the rows disagree
    print(error)  # USearch: shape-mismatch [usearch_dense_insert]
```

An `Error` keeps the engine mapped while it lives, since its name and message are the engine's own static text.
`library.status_name` and `status_from_name` spell and parse a `Status` through the engine's own name table, as their twins do for scalars, residencies, traversals, moods and dense metrics.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#errors).

## Left Unbound

- __Progress on loads and saves.__
  Their entry points take no config, so those calls run without a handler.
- __Deferred cursors and streams.__
  `DenseIndexDeferredOn` and the deferred receivers of the other modalities offer neither, since their pulls block.
- __Arrow converters.__
  The Arrow converters of `c/usearch/arrow.h`, which view an Arrow column as an input and export an arena's output as one.
- __Terrain datasets on disk.__
  `GeospatialTerrain` points at heights or fills them, and never names a dataset path, which every residency refuses.

## Design

- __A thin layer over the C ABI.__
  Every name follows `c/usearch/`: a C verb `usearch_dense_<verb>` is a `<verb>` here, and enums mirror C enums, never strings.
- __Pointers keep their types and their origins.__
  A C pointer that may be null is an `Optional[Pointer]`, a view's pointer type keeps the origin of the memory it points into, and only opaque handles and `void *` state cross as an integer `Address`.
- __The receiver chooses, the verb stays.__
  The index runs a verb on the calling thread, `on(executor)` blocks on an executor, and `deferred(executor)` submits it, all with the same arguments.
- __Deferred calls use the language's own idioms.__
  `status` polls through `usearch_outcome_status`, `wait` blocks through `usearch_outcome_wait`, `await` re-polls through Mojo's runtime, and the origins a `Deferred` holds keep everything it reads alive until it is gone.
- __No life of its own.__
  The binding starts no threads and keeps no queues; releasing a `Deferred` rides Mojo's destruction at last use, which waits for the call first.
- __Arenas belong to the caller and are reused, never shared.__
  Every output whose length scales with the call lands in an arena the caller passes, and a view's origin keeps that arena and its executor alive.
- __Nothing costs anything until it is used.__
  A blocking call keeps its outcome and outputs in stack slots and a deferred one inside its `Deferred`, so submitting allocates nothing, and an arena allocates only when a call writes into it.
- __`ScalarKind`, not `DType`.__
  Types drop `usearch_` and `_t` from their C names, except `ScalarKind`, which keeps clear of Mojo's built-in `DType`.
