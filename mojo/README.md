# USearch for Mojo

The Mojo package binds the C ABI in `c/usearch/`, opening the engine's shared library with `dlopen` rather than linking it, so a consumer builds with no linker flags of its own.
It needs the Mojo nightly the workspace pins, through pixi, on Linux x86-64, Linux AArch64 or macOS on Apple silicon.
On Linux it needs glibc 2.39 or newer, the first conda-forge sysroot whose kernel headers hold the `io_uring` flags the NVMe engine sets.
It exposes dense, sequence, shape and geospatial indexes.

## Installation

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
from usearch import Arena, DenseIndex, DenseMetric, DenseOptions, Executor, Key, Library, RowsView, ScalarKind

def main() raises:
    var library = Library()
    var options = DenseOptions(3, DenseMetric.ANGULAR, ScalarKind.BF16)  # the defaults, spelled out
    var index = DenseIndex.init_ram(library, options)  # one shard on every NUMA node
    index.reserve(1_000)

    var keys = [Key(integer=42), Key(integer=43)]
    var vectors = [Float32(0.2), 0.6, 0.4, Float32(0.1), 0.3, 0.9]
    index.insert(keys, RowsView.of(vectors, 3))  # on the calling thread

    var executor = Executor.for_ram(library, threads=4)
    var arena = Arena(executor)
    var query = [Float32(0.2), 0.6, 0.4]
    var matches = index.on(executor).search(RowsView.of(query, 3), 10, arena)  # the same verb, on an executor
    print(matches.query_keys(0)[0], matches.query_distances(0)[0])  # 00000000-0000-0000-0000-00000000002a 0.0
```

An index owns entries; an `Executor` owns the threads or streams a call runs on; an `Arena` owns the outputs a call writes.
`Library()` opens the engine once, and every handle created through it keeps it mapped.

## Receivers & Deferred Calls

The receiver chooses where a verb runs and how it completes, and the verb stays the same.
The index runs it on the calling thread, `index.on(executor)` blocks on an executor, and `index.deferred(executor)` submits it there and answers a `Deferred`:

```mojo
index.search(queries, 10, arena)                               # the calling thread
index.on(executor).search(queries, 10, arena)                  # blocking, holding the executor until it returns
var call = index.deferred(executor).search(queries, 10, arena)  # Deferred[...], final once waited
```

`DenseIndexOn` and `DenseIndexDeferredOn` offer the same verbs with the same arguments.
The blocking verbs are written once, in the `DenseVerbs` trait both the index and `DenseIndexOn` conform to.
Constructors address no index yet, so no receiver offers them; the ones whose C structure names an executor take one.

A `Deferred` keeps its outcome and outputs inline and never moves: the receiver builds it in your variable and submits it there, so it allocates nothing.
It uses the index, the executor, the arena and every input it was handed, which Mojo keeps alive for as long as the `Deferred` is.

```mojo
var call = index.deferred(executor).search(queries, 10, arena)  # running now
other_work()
ref matches = call.wait()  # blocks until final
print(matches.query_keys(0)[0])  # the matches, read in place from your arena
```

`wait` blocks in `usearch_outcome_wait` until the call is final, then answers the result or raises the failure, as many times as it is asked.
The result is the very `Matches` a blocking search answers, viewing the same arena, and `status` reads the outcome without blocking.
Inside an `async def`, `await call` answers the same, re-polling the status and yielding to Mojo's runtime while the call is pending; a task re-raises a failure as Mojo's own `Error`, which keeps the message but not the `status`:

```mojo
from std.runtime._asyncrt import create_raising_task  # Mojo's runtime entry point today

async def search_both(east: DenseIndex, west: DenseIndex, east_executor: Executor, west_executor: Executor,
                      queries: RowsView) raises -> Int:
    var east_arena = Arena(east_executor)  # holds east_executor's origin until it is freed
    var west_arena = Arena(west_executor)
    var east_call = east.deferred(east_executor).search(queries, 10, east_arena)  # running now
    var west_call = west.deferred(west_executor).search(queries, 10, west_arena)
    ref east_matches = await east_call  # raises the call's failure
    ref west_matches = await west_call
    return merge(east_matches, west_matches)

var both = create_raising_task(search_both(east, west, east_executor, west_executor, queries))
print(both^.wait())  # drives the coroutine on the runtime
```

Mojo still calls async experimental and reaches its runtime through underscored modules, so `await` and this entry point move to a public runtime once Mojo stabilizes one.
A failure this binding catches before the call crosses is final at once, and arrives through the same `status` and `wait`.
Mojo destroys a value at its last use, and destroying an unfinished `Deferred` waits for it.
Calls depending on each other are ordered by waiting on the first before submitting the second.

## Executors

One executor serves any number of indexes, and its residency must match the one their handles were built for.
`Executor(library)` owns nothing and runs every call handed it on the calling thread, whatever the handle's residency.
There is a constructor per C one, each taking every argument its own hardware has:

```mojo
var threads = Executor.for_ram(library, RamOptions.on(domains), threads=8)  # zero takes 7/8 of the cores
var streams = Executor.for_vram(library, VramOptions.on(devices))             # one host thread, a stream per device
var rings = Executor.for_nvme(library, threads=4)                             # one submission ring per thread
var uring = Executor.for_nvme(library, threads=4, nvme_class=NVMeClass.LINUX_URING)  # io_uring or refused
threads.drain(Mood.SPINNING)                                                # waits out the holding call, then keeps spinning
```

`for_nvme` takes an `NVMeClass` to submit through, opened exactly or refused, while `NVMeClass.UNKNOWN` tries io_uring, then AIO, then blocking reads, and its `cpu_class_ceiling` caps the class its threads dispatch under.

One call holds an executor at a time, while index handles stay freely concurrent, so threads that genuinely overlap take one executor apiece.
A second call finding the executor held finishes at once with `Status.CONTENDED`, and nothing queues.
A deferred call on a RAM or NVMe executor is handed to its pool, whose first worker runs the sequential steps and forks and joins each parallel step, so polling alone finishes it, and its progress handler and predicate run on the pool's threads.
A call without an executor, or any call in a build without OS threads, runs inline, and a VRAM verb returns with the call final unless its documentation says its stream finishes it.

## Arenas

Every output whose length only the call knows, such as matches, rows, products, monoliths and cursor or stream batches, lands in an `Arena` you pass, and the verb answers a view over it without copying.
`Arena(executor)` places it where that executor computes, decided once, and `Arena(library)` makes host pages for the calling thread.
Each call rewinds its arena, so the previous call's views die and a steady loop allocates once.
To keep a result past the next call, or to read one while making the next, pass that call another arena.
An arena serves one call at a time, so each deferred call needs its own.
A view's origin keeps its arena alive.
A view read after a later call took its arena fails as `Contended`.
A slice or segment an accessor returned is valid only until the arena's next call.
Every result is read in place as a host `Span`, so `Arena(executor)` refuses with `Status.DEVICE` an executor whose memory the host may not read, as CUDA and ROCm device memory, while Apple's shared memory passes; `arena.describe()` reports the device, its vendor and `host_access`, and a VRAM arena serves only that executor's calls.
Every arena holds the origin of the executor that made it, so Mojo frees the arena before that executor.

```mojo
var arena = Arena(executor)  # Arena(library) makes host pages for the calling thread
for position in range(len(batches)):
    var matches = index.on(executor).search(batches[position], 10, arena)  # rewinds: the last batch's matches are gone
    total += matches.query_distances(0)[0]

var found = Arena(executor)
var fetched = Arena(executor)  # two live results, two arenas
var hits = index.on(executor).search(query, 10, found)
for key in hits.query_keys(0):
    rerank(key, index.on(executor).get[DType.float32](key, fetched))

var east_executor = Executor.for_ram(library, threads=4)
var west_executor = Executor.for_ram(library, threads=4)  # one executor and one arena per submitted call
var east_arena = Arena(east_executor)
var west_arena = Arena(west_executor)
var east = east_shard.deferred(east_executor).search(queries, 10, east_arena)
var west = west_shard.deferred(west_executor).search(queries, 10, west_arena)
print(east.wait().query_keys(0)[0], west.wait().query_keys(0)[0])
```

The arena is the verb's last required argument, before the optional config, on every receiver.
A call that finds its arena serving another call finishes with `Status.CONTENDED` and rewinds nothing, so the holder's views stay readable.
A call that fails for any other reason still rewinds it.

## Keys

A key is 128 bits of opaque identity, rendered as a lowercase dashed UUID.
Keys need not be unique: several entries may share one, and `count` reports how many.

```mojo
var key = Key(integer=42)
print(key)                     # 00000000-0000-0000-0000-00000000002a
print(key.as_integer().value()) # 42
```

## Errors

Every fallible entry point raises `Error` and nothing else, since Mojo allows one error type per function.
An `Error` holds a `Status` shared with the C interface, so a fault this binding catches before the boundary reports the status the engine would have reported for the same fault:

```mojo
try:
    index.insert(keys, vectors)
except error:
    if error.status == Status.SHAPE_MISMATCH:
        pass  # the keys and the rows disagree
    print(error)  # USearch: shape-mismatch [usearch_dense_insert]
```

An `Error` keeps the engine mapped while it lives, since its name and message are the engine's own static text.
`library.status_name` and `status_from_name` spell and parse a `Status` through the engine's own name table, as their twins do for scalars, residencies, traversals, moods and dense metrics:

```mojo
print(library.status_name(Status.READ_ONLY), library.scalar_name(ScalarKind.BF16))  # read-only bf16
```

## Residency

Where the payload lives is the constructor's name, as in the C lifecycle verbs, so a residency an index lacks has no constructor to call.
Each takes only the placement its own hardware has, one shard per entry, and leaving it out derives one.

```mojo
var domains = [Int32(0), Int32(1)]
var in_ram = DenseIndex.init_ram(library, options, RamOptions.on(domains))  # one graph per socket
var devices = [Int32(0), Int32(1), Int32(2), Int32(3)]
var in_vram = DenseIndex.init_vram(library, options, VramOptions.on(devices))  # sharded, never replicated
var on_nvme = DenseIndex.view_nvme(Executor.for_nvme(library), "index.safegraphs", key_table_limit=1 << 30)
```

An NVMe view serves a checkpoint in place, and external-memory graphs are never modified in place.
A nonzero `key_table_limit` holds a key table of up to that many bytes on the executor's memory domain; without one, `count`, `get`, `sample`, MaxSim and hinted searches answer `Status.UNSUPPORTED`.
`load_nvme` takes the same arguments and opens a manifest writable, so `refine` rewrites its parts one at a time, while a lone monolith answers `Status.UNSUPPORTED`.

## Serialization

Checkpoints ride the SafeGraphs interchange format, and the path extension picks the layout.
A `.safegraphs` path is one self-describing monolith; a `.safegraphs.json` path is a manifest cataloging many, with every shard path resolved relative to it.
In-memory buffers hold single monoliths only.

```mojo
index.on(executor).save("index.safegraphs")
var restored = DenseIndex.load_ram(executor, "index.safegraphs")
var viewed = DenseIndex.view_ram(library, "index.safegraphs")  # read-only, served from the mapping
var metadata = dense_metadata_read(executor, "index.safegraphs")  # geometry without loading a shard

var monolith = index.save_buffer(arena)
var copied = DenseIndex.load_ram_buffer(executor, monolith.bytes())
```

Loading creates the index, freezing its geometry from the checkpoint's own headers.
The metadata holds only the four fields a checkpoint froze, so `values_per_key` and the placement stay yours to pass to the load.

## Dense Indexes

`DenseOptions` freezes an index's geometry: its dimensions, metric, quantization, connectivity and `values_per_key`, angular over `BF16` vectors unless told otherwise, with every zeroed optional field derived.
`DenseMetric` names `INNER`, `ANGULAR`, `EUCLIDEAN`, `HAMMING` and `JACCARD`; the last two read vectors as `ScalarKind.U1X8` bit sets and refuse any other quantization.
Insertions and searches overlap freely on one handle: a search never writes to the graph, and an insertion publishes an entry only once it is reachable.
`multiply`, `maxsim` and `attend` treat the index as a sparse operand, folding their arithmetic into the walk instead of materializing a match list, and need logits rather than distances, so they run on `DenseMetric.INNER` alone and refuse other metrics with `Status.CONFIG_MISMATCH`.

### Rows & Scalars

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
        print(query, matches.query_keys(query)[rank], matches.query_distances(query)[rank])
```

The breadth of the candidates rides each call as `expansion_factor` rather than the handle, so a recall sweep runs against one immutable index with no mutation between points.
`DenseSearchConfig(traversal=Traversal.SCAN)` scores every entry instead of walking, on RAM and NVMe handles, which gives that sweep its exact ground truth.

### Filtered Search

A `predicate` in the `DenseSearchConfig` admits only the keys it approves, while non-matching entries still route the traversal, so recall does not collapse at low selectivity.
`PredicateArguments.each` compiles a Mojo function judging one key into a cheap handler, asked as candidates are scored, against a state it reads through a pointer:

```mojo
def owned_by(key: Key, tenant: Pointer[UInt64, MutAnyOrigin]) -> Bool:
    return key.as_integer().value() >> 32 == tenant[]

var predicate = PredicateArguments.each[owned_by](tenant_slot)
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
var stored = index.get[DType.float32](Key(integer=42), arena)  # empty when the key is absent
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
    print(batch.keys()[0], len(batch.links(0)))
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

### Refinement

`refine` re-runs the neighbor selection over entries already in the graph, returning a `DenseRefineReport`: the entries re-selected and changed, the islands found and reconnected, the neighborhoods re-stitched with the links added and dropped, the `verdict`, and the health checks opening the round and closing the heal.
A batch built at a low expansion factor reaches the quality of a slower build afterwards, and a `verdict` other than `RefineVerdict.IMPROVED` is what settled looks like:

```mojo
while index.on(executor).refine().verdict == RefineVerdict.IMPROVED:
    pass
```

A `DenseRefinePlan` made from the index it refines, which it keeps alive until finished, makes the rounds resumable once passed through the config: the first refine opens it, a cancel from the progress handler leaves it live, the next refine continues where it stopped, and `refine_plan_finish` closes it and reports the whole plan.
A `PhaseProgress` slot receives where each call stopped, its `Phase` spelled by `library.phase_name`.

```mojo
var plan = DenseRefinePlan(index)
var progress = PhaseProgress()
_ = index.on(executor).refine(DenseRefineConfig(plan=Pointer(to=plan), phase=Pointer(to=progress)))
var whole = index.on(executor).refine_plan_finish(plan^)
```

### Resharding

`dense_reshard` moves the entries of its sources into its targets, keeping their links rather than re-inserting their vectors, then runs a round on every target that took entries and reports it as `refine` does.
Several sources into one target among them gather into it, one source into several empty targets cuts it into one graph-local part apiece, and one index as its only source and target recuts its own shards; a source the targets do not name ends empty and live.
Both lists are spans of one list of indexes, so an index can be a source and a target at once:

```mojo
var parts = List[DenseIndex]()
parts.append(index^)
parts.append(shard^)
_ = dense_reshard(executor, parts, Span(parts)[0:1])  # gathers the shard into the index, leaving it empty
_ = dense_reshard(executor, Span(parts)[0:1], Span(parts)[0:1], DenseReshardConfig(ram=RamOptions(), shard_capacity=10_000_000))
```

`dense_reshard_deferred` submits the same call and answers a `Deferred`, and a `DenseReshardPlan` made from the same sources and targets resumes it as a refine plan does, keeping them alive until finished, closed by `dense_reshard_plan_finish` or `dense_reshard_plan_finish_deferred`.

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
The keys land as `multiply`'s pairs do, query `i` spanning `offsets()[i]` up to `offsets()[i + 1]`, largest score first, and a zero `wanted` keeps every key a query scored.

```mojo
var documents = index.on(executor).maxsim(tokens, tokens_per_query, 10, arena)  # DenseProducts, as multiply answers
var offsets = documents.offsets()
for query in range(documents.queries):
    print(query, Int(offsets[query + 1] - offsets[query]), "documents")
```

### Attention

`attend` is Flash Attention folded into the walk: every key it scores folds into each head's running maximum, partition and weighted value sum, with no top-k cut, and the attended rows land in the arena already divided by the partition.
The index stores no values, so a `ValueLookup` resolves every scored batch of keys to value rows, `columns` values of `scalar` apiece, the index's own width and kind, which it checks before answering any row.
A key without a row refuses the call with `Status.SHAPE_MISMATCH`, since a missing row is a wrong softmax rather than a smaller one.
A VRAM index calls its lookup inside the device walk, so there `value_lookup` must be a `__device__` function's address, read with `cudaMemcpyFromSymbol` on NVIDIA or `hipMemcpyFromSymbol` on AMD; a host function there is undefined, never refused.

```mojo
def value_rows(
    state: Address, keys: Pointer[Key, ImmUntrackedOrigin], count: c_size_t,
    scalar: ScalarKind, columns: c_size_t, rows: Pointer[Address, MutAnyOrigin],
) abi("C"):
    ...  # write one row address per key, or NULL_ADDRESS when it has none

var carry = List[DenseSoftmaxState](length=queries_count, fill=DenseSoftmaxState())
var context = index.on(executor).attend[DType.float32](
    queries, value_rows, cache_address, arena, DenseAttendConfig(head_count=8, carry=carry)
)
```

With `head_count=8`, row `t * 8 + h` of the queries is head `h` of token `t`, and the heads of one token share its walk.
A `carry` of one `DenseSoftmaxState` per query row, which you own, folds this branch into another over the same queries, such as a recent window kept out of the index; a shorter one is refused, since the C structure holds no count for it.

### Introspection

Describe an index's size, memory and dispatched class, count a key, audit how much of the graph a search reaches, and print the library's version and kernels:

```mojo
var description = index.describe()
print(description.size, description.memory_usage, library.cpu_class_name(description.cpu_class))  # the class dispatch picked
print(index.count(Key(integer=42)))  # entries sharing one key

var reachability = index.health()
print(reachability.reachable, "of", reachability.audited, "entries reachable")
print(library.version_name(), library.capabilities_available())
```

`health` measures how much of the graph a search reaches from the root; entries it misses stay unfound until a `refine` re-links them.
`library.dense_dtypes_compiled()`, `shapes_metrics_compiled()`, `shapes_dtypes_compiled()`, `sequence_metrics_compiled()` and `geospatial_relations_compiled()` are masks of the members the loaded build ships, bit `n` for the member of code `n`, and a member left out is refused with `UNSUPPORTED`.

## Sequence Indexes

A `SequenceIndex` searches proteins under alignment, DNA and RNA under shifted overlap, and UTF-8 text under window containment.
Its sequences cross as a `TapeView`, the Apache Arrow `Binary` layout of bytes end to end around one more offset than entries: a `Tape` packs separate entries, and `TapeView.of` wraps the two runs of an Arrow column as they are.

```mojo
var index = SequenceIndex.init_ram(library, SequenceOptions(SequenceMetric.UTF8_CONTAINMENT))
var words = Tape[DType.uint8]()
for word in ["The quick brown fox", "A lazy dog", "Pack my box"]:
    words.append(word)
index.insert([Key(integer=1), Key(integer=2), Key(integer=3)], words.view())

var query = Tape[DType.uint8]()
query.append("BROWN FOX")
var matches = index.search(query.view(), 1, arena)
print(matches.query_keys(0)[0], matches.query_distances(0)[0])  # 1, whatever the case
```

The metric is `SequenceMetric.PROTEIN_ALIGNMENT`, `DNA_OVERLAP` or `UTF8_CONTAINMENT`, the default.
Each metric stores a sequence folded, so `get` returns the stored form rather than the inserted bytes: packed class codes for a protein, one class code a byte for DNA, and case-folded UTF-8 for text.
Optional `SequenceCosts` give 256 × 256 similarities between raw bytes and a gap cost in place of the metric's own, and a containment refuses them.
`SequenceOptions.sketch_bytes` sets the bytes of the sketch in front of each stored sequence, a multiple of four, where zero takes the metric's default of 512 for protein alignment and UTF-8 containment.
A DNA overlap keeps no sketch and refuses any.
Text folds its case inside the engine, so inputs are raw bytes and there is nothing to pack.
A checkpoint records the costs, so loads and views take none.
`get` writes a key's sequences into an arena as `TapeEntries`, and `count` reports a key's entries with their total and largest byte lengths.
The verbs come from `SequenceVerbs`, and the receivers, reports and plans work as the dense ones do: `refine` and `sequence_reshard` take a `SequenceRefinePlan` or a `SequenceReshardPlan` and answer a `DenseRefineReport`.

## Shape Indexes

A `ShapesIndex` searches 3D point clouds of any size, like molecules, conformers and protein backbones, invariant to rotation and translation, and the unordered kinds to reflection and point order too.
Its tape holds `x`, `y` and `z` of every point end to end, with offsets that count points, as an Arrow `List` column lays them out:

```mojo
var index = ShapesIndex.init_ram(library)  # Chamfer over f32 points
var clouds = Tape[DType.float32, 3]()
clouds.append([Float32(0), 0, 0, 1.1, 0, 0])
clouds.append([Float32(0), 0, 0, 1.5, 0, 0, 0, 1.5, 0])
index.insert([Key(integer=1), Key(integer=2)], clouds.view())

var probe = Tape[DType.float32, 3]()
probe.append([Float32(0), 0, 0, 1, 0, 0])
print(index.search(probe.view(), 1, arena).query_keys(0)[0])  # 1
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

var nearby = index.within(Span(stops)[0:1], 2000, arena)
print(len(nearby.query_keys(0)))  # 2: both Paris stops within two kilometres, in chord metres
```

`within` reports every entry the relation admits inside the radius, however many, while `search` ranks the `wanted` nearest, a zero `metres` ranking by distance alone.
The relation is a field of each call's config: `NEAR` widens the radius by both positions' accuracies, `SEES` and `SEEN` test the view cones, and `VISIBLE` tests a line of sight over the `GeospatialTerrain` the handle was built with, read in place whole by `GeospatialTerrain.of` or filled on demand by `GeospatialTerrain.filled`.
`get` returns a key's observations within the stored rounding.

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
  Every output whose length scales with the call lands in an arena the caller passes, and a view's origin keeps that arena alive.
- __Nothing costs anything until it is used.__
  A blocking call keeps its outcome and outputs in stack slots and a deferred one inside its `Deferred`, so submitting allocates nothing, and an arena allocates only when a call writes into it.
- __`ScalarKind`, not `Scalar`.__
  Types drop `usearch_` and `_t` from their C names, except `ScalarKind`, which keeps clear of Mojo's built-in `Scalar`.
