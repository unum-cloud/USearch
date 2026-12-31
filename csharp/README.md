# USearch for C#

The C# binding calls the flat C interface in `c/usearch/` through source-generated `[LibraryImport]` stubs over `libusearch_shared`, so it compiles no native shim of its own.
It exposes dense, sequence, shape and geospatial indexes, with `using` releasing every handle and `await` finishing every deferred call.

## Installation

Install from NuGet, which ships the native library for Linux and Windows on x64 and for macOS on Arm64:

```sh
dotnet add package Cloud.Unum.USearch
```

The package targets `net10.0`, the long-term-support release supported through November 2028.
Building from source compiles the C library first, then places it where the package looks for its native assets:

```sh
cmake --preset relwithdebinfo -D USEARCH_BUILD_LIBRARIES=1
cmake --build --preset relwithdebinfo
mkdir -p csharp/lib/runtimes/osx-arm64/native                   # Or linux-x64 with the .so
cp build_relwithdebinfo/libusearch_shared.dylib csharp/lib/runtimes/osx-arm64/native
cd csharp && dotnet test
```

The package holds the default selection: the `bf16`, `u1x8`, `i8` and `e4m3` dense types, and no sequence, shapes or geospatial member, which answer `Status.Unsupported`.
The `relwithdebinfo` preset above compiles every member, and `-D USEARCH_SEQUENCE_METRICS`, `-D USEARCH_SHAPES_METRICS` and `-D USEARCH_GEOSPATIAL_RELATIONS` name a narrower set.
`Library.DenseDTypesCompiled`, `ShapesMetricsCompiled`, `ShapesDTypesCompiled`, `SequenceMetricsCompiled` and `GeospatialRelationsCompiled` report what the loaded library holds, as masks.

## Quickstart

Build an angular `bf16` index of 3-dimensional vectors in RAM, insert one under key 42 on the calling thread, then search for it on a thread pool:

```csharp
using Cloud.Unum.USearch;

DenseOptions options = DenseOptions.Default with  // Angular metric, BF16 quantization
{
    Metric = DenseMetric.Angular,                 // Or Inner, Euclidean, Hamming, Jaccard
    Quantization = DType.BF16,                    // Or F16, E5M2, E4M3, E3M2, E2M3, I8, U8, U1x8
    Dimensions = 3,                               // Frozen at init; zero is refused
    Connectivity = 16,                            // Connections per node in the graph, optional
    ValuesPerKey = 1,                             // Upper bound on entries sharing one key, optional
};

using DenseIndex index = DenseIndex.InitRAM(options);
index.Reserve(1_000);                             // Optional capacity hint; inserts grow on demand

Key[] keys = [42UL];
float[] vector = [0.2f, 0.6f, 0.4f];
index.Insert(keys, RowsView.RowsOf<float>(vector, dimensions: 3));                // On the caller's thread

using Executor pool = Executor.ForRAM();                                         // The threads a receiver names
using Arena arena = new(pool, Residency.RAM);                                    // Where outputs land, reused
Matches found = index.On(pool).Search(RowsView.RowsOf<float>(vector, 3), wanted: 10, arena); // The same verb, on the pool
Key nearest = found[0].Keys[0];                                                  // 00000000-0000-0000-0000-00000000002a
double distance = found[0].Distances[0];
```

## Dense Indexes

`DenseOptions` is immutable, so a variant comes from `DenseOptions.Default with { ... }` rather than from mutating a value another handle may already have been built from.

### Rows & DTypes

Every batch argument is a `RowsView`: a caller-owned slab viewed as rows of equal width, holding its row count, its logical width, its byte pitch, and the scalar kind its values hold.
A single vector is a one-row matrix, and the input scalar type is independent of the stored quantization, since the library converts on ingest.

```csharp
float[] rows = [0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f];
RowsView packed = RowsView.RowsOf<float>(rows, dimensions: 3);              // Three rows, pitch 12 bytes

byte[] bits = new byte[16];
RowsView bitsets = RowsView.RowsOf<byte>(bits, dimensions: 64, DType.U1x8);   // Two rows, pitch 8 bytes

float[] padded = new float[2 * 8];
RowsView strided = RowsView.StridedRowsOf<float>(                          // The layout a mapped dataset arrives in
    padded, rows: 2, dimensions: 3, strideBytes: 8 * sizeof(float), DType.F32);
```

The kind travels with the slab rather than being derived from its element type, which is what makes the packed sub-byte kinds reachable: sixty-four `DType.U1x8` dimensions occupy eight bytes, not sixty-four.

A `RowsView` only points at memory it never owns: it holds the `Memory<T>` it was built from, so the slab stays reachable for as long as the view is, and a deferred call pins it until final.

### Search

Insert a batch of rows on the pool, then search each of them for its four nearest entries, read back per query:

```csharp
Key[] keys = [1UL, 2UL, 3UL];
DenseTraversalStats stats = new();
index.On(pool).Insert(keys, packed, expansionFactor: 128, stats: stats);

Matches found = index.On(pool).Search(packed, wanted: 4, arena, expansionFactor: 64);
for (int query = 0; query < found.Queries; query++)
{
    ReadOnlySpan<Key> matched = found[query].Keys;              // Already trimmed to the true count
    ReadOnlySpan<double> distances = found[query].Distances;
}
```

The breadth of the candidates rides each call rather than the handle, so a recall sweep runs against one immutable index with no mutation between points.
`traversal: Traversal.Scan` scores every entry instead of walking, on RAM and NVMe handles, which gives that sweep its exact ground truth; a VRAM handle refuses a scan with `Status.Unsupported`.
`DenseTraversalStats` is a pure output, overwritten by every call it is passed to, and `Accumulate` folds one call's counters into another's to total a run of batches.

A sweep reuses one arena across every point, which keeps its high-water mark, so nothing is allocated between them:

```csharp
foreach (int breadth in new[] { 16, 32, 64, 128 })
{
    Matches point = index.On(pool).Search(packed, wanted: 10, arena, expansionFactor: (ulong)breadth);
    // Read `point` here: the next point's call rewinds the arena
}
```

### Filtered Search

A predicate admits or rejects each candidate by its key, here keeping the even ones:

```csharp
Matches admitted = index.On(pool).Search(
    RowsView.RowsOf<float>(vector, dimensions: 3), wanted: 10, arena,
    predicate: KeyPredicate.Each(key => key.TryGetUInt64(out ulong identity) && identity % 2 == 0));
```

Rejected entries still route the traversal, so recall does not collapse at low selectivity.
The predicate runs on the executor's worker threads, so it must be safe for concurrent use.
`KeyPredicate.Each` answers one key at a time, asked as candidates are scored, while `KeyPredicate.Batch` writes an `Admission` for every key of a span, each starting as `Admission.Reject`, and is asked once per traversal round, for a handler that pays per call, such as a lookup in an external database.
`KeyPredicate.Batch(handler, PredicateCost.Cheap)` asks it as candidates arrive instead.
It must not throw: an exception escaping it terminates the process.
`Maxsim` and `Multiply` take the same `predicate` argument.
A host predicate cannot narrow a device walk, so a VRAM handle refuses one with `Status.Unsupported`.

### Retrieval and Streaming

Read back the vectors stored under a key, walk every entry in batches with a cursor, or pull matches nearest-first from a stream for as long as you need them:

```csharp
DenseVectors vectors = index.On(pool).Get<F32>(key, arena);         // Every entry under the key, zero-copy
ReadOnlySpan<float> first = vectors.Row<float>(0);                  // As wide as vectors.Columns

using DenseCursor cursor = index.Cursor();             // Each entry once, in storage order; `Cursor([key])` walks out from a key
for (DenseBatch batch = cursor.On(pool).Next(128, arena); batch.Count != 0; batch = cursor.On(pool).Next(128, arena))
{
    ReadOnlySpan<Key> page = batch.Keys;               // Pass `links: true` for `batch.Links(entry)`; vectors come from `Get`
}

using DenseSearchStream stream = index.On(pool).SearchStream(RowsView.RowsOf<float>(vector, dimensions: 3));
QueryMatches nearer = stream.Next(8, arena);             // Resumable nearest-neighbor stream
```

A cursor or stream keeps walk state rather than a thread and keeps its index alive until disposed.
Disposing an index releases its memory and files at once and makes every later call on it and on its cursors fail with `Status.Uninitialized`, while the finalizer frees the small handle left once nothing references the index or its cursors.
A cursor keeps no executor: a pull on it runs on the caller's thread, and one through `cursor.On(executor)` blocks on that executor; a stream pulls on the executor of the receiver that opened it.
Every pull takes its arena, so one arena serves a scan and any other verb between pulls, and a drained pull answers an empty view.

### Sampling

Draw a connected sample of 256 keys around a focus for a 3D view, placed beside the keys already on screen:

```csharp
Sample drawn = index.On(pool).Sample(
    256, arena, new DenseSampleConfig { Shown = shown, ShownCoordinates = shownXyz, Focus = near, Seed = 42 });
```

`Sample` draws keys around a focus, each hanging from a shown or earlier draw, and places them in three dimensions beside the keys already shown, so a view grows one connected sample as it zooms.
Its `Keys`, `EntryOrdinals`, `Parents` and `Coordinates` read in place from the arena.

### Refinement

Once insertions are done, run one refinement pass over the whole index, with a wider expansion than the inserts used:

```csharp
RefineReport report = index.On(pool).Refine(expansionFactor: 256);
```

Refinement re-selects the neighbors of every stored entry against the finished graph, improving edges that were chosen when the graph around them was still incomplete.
It is a build step rather than a repair: a cheap insertion pass followed by one refinement reaches a better graph, in less total time, than a single expensive insertion pass, so a wide expansion factor belongs here rather than in `Insert`.
The return is a `RefineReport` of the nodes re-selected and `Changed`, the islands found and reconnected, the neighborhoods re-stitched with the links added and dropped, the `Verdict`, and the `Opening` and `Reachability` health checks around the round; a caller loops until the `Verdict` is no longer `RefineVerdict.Improved`.
Searches may run throughout.
On a loaded NVMe handle `memoryLimit` bounds the bytes a round holds for the one part it rewrites: zero rounds the part in RAM, and a smaller budget streams its rounds from the drives.

```csharp
using DenseRefinePlan plan = new();
index.On(pool).Refine(progress: (completed, total) => !userStopped, plan: plan);    // A stop keeps the round
PhaseProgress stopped = plan.Phase;                                                 // Phase.Gather, 3 of 5, say
index.On(pool).Refine(plan: plan);                                                  // Continues where it stopped
RefineReport whole = index.On(pool).RefinePlanFinish(plan);                         // Closes the plan and reopens the index
```

A `progress` delegate hears every phase's units and may stop the round at that barrier by answering false, which raises `Status.Cancelled`.
Without a plan a stop closes the round; with one, the plan stays live, its `Phase` says where the round stopped, and the next call naming it continues.
Until the finish, or until the plan is disposed or collected, the index admits no insertion and no save.
A finish refused by a busy executor leaves the plan live for another try.

### Resharding

Gather shards into one index, cut one into several, or recut an index's own shards in place, all through one verb:

```csharp
index.On(pool).Reshard([index, shard1, shard2], [index]);                         // Gathers both shards into the index
index.On(pool).Reshard([index], [left, right], seed: 7);                          // Cuts the index into two empty targets
index.On(pool).Reshard([index], [index], memoryDomains: [], shardCapacity: 10_000_000); // Recuts its own shards in place
```

`Reshard` moves the entries of its sources into its targets, keeping their links rather than re-inserting their vectors, then runs a round on every target that took entries.
Every handle is checked before the first entry moves, so a refusal moves nothing, and every handle stays yours: a source the targets do not name ends empty and live.
Its `progress` delegate stops only the closing rounds, never a move, and a `DenseReshardPlan` keeps a stopped reshard for the next call as a refine plan does, closed by `ReshardPlanFinish`.

### Sparse Multiplication

Multiply a batch of rows against the index and keep every product the walks scored, not only the best matches:

```csharp
DenseProducts products = index.On(pool).Multiply(RowsView.RowsOf<float>(left, dimensions: 3), arena, wanted: 64);
ReadOnlySpan<Key> reached = products.Keys(0);         // Every indexed entry the first walk scored
ReadOnlySpan<double> dots = products.Scores(0);       // Paired with those keys, in traversal order
```

Every pair a traversal scored is an exact product the caller would otherwise recompute, so `Multiply` hands them all back, ragged per left row, with their offsets in the arena beside them.
It runs on the inner-product kinds alone, and the pairs a walk never reaches are the low and negative products.

### Late Interaction

Score multi-vector documents as ColBERT does, storing each document's token rows under one key and summing each query token's best match:

```csharp
DenseOptions colbert = DenseOptions.Default with
{
    Dimensions = 128,
    Metric = DenseMetric.Inner,      // Only the inner-product kinds score logits
    Quantization = DType.BF16,
    ValuesPerKey = 32,               // A document is one key holding its token rows
};

DenseProducts scored = index.On(pool).Maxsim(RowsView.RowsOf<float>(queryTokens, dimensions: 128), rowsPerQuery: 32, wanted: 10, arena);
ReadOnlySpan<Key> documents = scored.Keys(0);         // The first query's best documents, largest first
ReadOnlySpan<double> totals = scored.Scores(0);       // Each document's summed maxima
```

Every query row takes its best match within a key, and those maxima sum to that key's score, so the wanted count is the "k" over documents rather than over rows.
Each query lands a ragged run in the arena, the same `DenseProducts` that `Multiply` returns, and a wanted count of zero keeps every document the query scored.
That is what a values-per-key bound above one exists for, and a graph frozen under a distance kind refuses with `Status.ConfigMismatch`.

### Introspection

Describe an index, audit how much of its graph a search reaches, count the entries under a key, and list the kernel families this machine runs:

```csharp
DenseIndexDescription description = index.Describe();       // Metadata, size, capacity, memory, capabilities
DenseReachability reachability = index.On(pool).Health();   // Audited, Reachable, DepthFromRoot
ulong stored = index.On(pool).Count(key);                   // Entries under the key; Contains(key) tests for any
string kernels = Library.CapabilitiesAvailable;
```

`Health` measures how much of the graph a search reaches from the root; entries it misses stay unfound until a refinement re-links them.
`Library` also reports the linked library's `Version` and the `CapabilitiesCompiled` into it, tied to no index.

## Sequence Indexes

A sequence index searches proteins under alignment, DNA and RNA under overlap, and UTF-8 text under containment.
Variable-length entries cross as a `TapeView<TElement>`, the Apache Arrow layout: elements end to end and one more offset than entries, which `TapeView.UTF8` and `TapeView.Bytes` pack and `TapeView.Of` wraps an Arrow column as it is:

```csharp
using SequenceIndex index = SequenceIndex.InitRAM(new SequenceOptions { Metric = SequenceMetric.UTF8Containment });
Key[] keys = [1UL, 2UL, 3UL];
index.Insert(keys, TapeView.UTF8("The quick brown fox", "A lazy dog", "Pack my box"));

Matches found = index.Search(TapeView.UTF8("BROWN FOX"), wanted: 1, arena);
Key nearest = found[0].Keys[0];                   // Key 1, whatever the case
double distance = found[0].Distances[0];          // under 2^-15: holds every query window
```

`SequenceMetric.ProteinAlignment` aligns end to end under BLOSUM62, `SequenceMetric.DNAOverlap` aligns one read sliding over the other on either strand, and `SequenceMetric.UTF8Containment` scores the share of the query's windows the stored side lacks.
Each metric stores a sequence folded, so `Get` returns the stored form rather than the inserted bytes: packed class codes for a protein, one class code a byte for DNA, and case-folded UTF-8 for text.
Text folds its case inside the engine, so inputs are raw bytes and there is nothing to pack.
Optional `SequenceCosts` give 256 × 256 similarities between raw bytes and a gap cost in place of the metric's own, and a containment refuses them.
`SequenceOptions.SketchBytes` sets the bytes of the sketch in front of each stored sequence, a multiple of four, where zero takes the metric's default of 512 for protein alignment and UTF-8 containment.
A DNA overlap keeps no sketch and refuses any.
A checkpoint records the costs, so loads and views take none.
`Get` writes a key's sequences into an arena as a `Tape`, read with `Entry<byte>`, and `Count` reports a key's total and largest byte lengths.
The verbs, receivers, plans and reports are the dense ones: `Refine`, `Reshard` and their `SequenceRefinePlan` and `SequenceReshardPlan`, cursors and `Sample`, all reporting through `RefineReport` and `DenseTraversalStats`.

## Shape Indexes

A shape index searches 3D point clouds of any size, like molecules and conformers, invariant to rotation and translation, and the unordered kinds to reflection and point order too.
Its tape holds points end to end, `x`, `y` and `z` interleaved, with offsets that count points:

```csharp
using ShapesIndex index = ShapesIndex.InitRAM(ShapesOptions.Default);   // Chamfer over F32 points
Key[] keys = [1UL, 2UL];
float[] pair = [0, 0, 0, 1.1f, 0, 0];
float[] triple = [0, 0, 0, 1.5f, 0, 0, 0, 1.5f, 0];
index.Insert(keys, TapeView.Points(pair, triple));    // A 2-atom and a 3-atom molecule

float[] query = [0, 0, 0, 1.0f, 0, 0];
Matches found = index.Search(TapeView.Points(query), wanted: 1, arena);
Key nearest = found[0].Keys[0];                   // Key 1
```

The metrics are Chamfer, Hausdorff, Gromov-Wasserstein, Wasserstein-Procrustes and Warping-Procrustes, over `F16` or `F32` storage, whatever scalar the points arrive in.
`ProteinSuperposition` and `RNASuperposition` compare ordered backbones, tell mirror images and reversed chains apart.
A non-zero `Points` freezes every shape's point count.
`Get<TScalar>` converts each shape to the scalar it names and returns it in its inserted pose, and `Count` reports a key's total and largest point counts.

## Geospatial Indexes

A geospatial index searches observations on and above the Earth, like photos, video frames and sensor fixes.
`GeospatialObservation` is the library's own eleven doubles, so an array of them crosses with no copy; a field no device recorded stays NaN, which only widens the tests that read it, and `GeospatialObservation.At` fills every field but the position that way:

```csharp
using GeospatialIndex index = GeospatialIndex.InitRAM(new GeospatialOptions());
GeospatialObservation[] stops =
[
    GeospatialObservation.At(51.5308, -0.1238),
    GeospatialObservation.At(51.5320, -0.1233),
    GeospatialObservation.At(51.5033, -0.1196),
];
Key[] keys = [1UL, 2UL, 3UL];
index.Insert(keys, stops);

DenseProducts nearby = index.Within(stops.AsMemory(0, 1), arena, new GeospatialTolerance(Metres: 500));
ReadOnlySpan<Key> found = nearby.Keys(0);         // Keys 1 and 2, the stops within 500 metres
ReadOnlySpan<double> chords = nearby.Scores(0);   // In chord metres
```

`Within` reports every entry the relation admits inside the radius, however many, while `Search` ranks the `wanted` nearest, a zero `Metres` ranking by distance alone.
The relation is an argument of each call: `Near` widens the radius by both positions' accuracies, `Sees` and `Seen` test the view cones, and `Visible` needs the `GeospatialTerrain` the handle was built over, which no checkpoint holds, so every load names it again.
`Get` returns a key's observations within the stored rounding, and `Count` reports how many a key holds.

## Keys

Integer identities convert implicitly, so `42UL` is a key and `TryGetUInt64` reads one back, while `Key.FromGuid` and `Key.ToGuid` cross to `System.Guid`, where a time-ordered `Guid.CreateVersion7()` key comes from.
`Key.Parse` reads dashes as separators rather than positions, so they may sit anywhere or nowhere, and `Key.TryParse` takes text that may be malformed.

```csharp
Key small = 42UL;                                                 // 00000000-0000-0000-0000-00000000002a
Key parsed = Key.Parse("0123abcd-4567-89ef-fedc-ba9876543210");
Key ordered = Key.FromGuid(Guid.CreateVersion7());
bool integral = small.TryGetUInt64(out ulong identity);
```

The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#keys).

## Residency

Where the payload lives is the constructor's name, so a residency an index lacks has no constructor to call.
Each takes only the placement its own hardware has, as memory domains, devices or paths, and an empty list derives the placement, except of devices, which a VRAM index always names.

```csharp
using DenseIndex inRAM = DenseIndex.InitRAM(options, memoryDomains: [0, 1]);      // One graph per socket
using DenseIndex inVRAM = DenseIndex.InitVRAM(options, devices: [0, 1, 2, 3]);    // Sharded, never replicated
using DenseIndex uploaded = DenseIndex.LoadVRAM("index.safegraphs", devices: [0, 1]);
using DenseIndex onDisk = DenseIndex.ViewNVME("index.safegraphs.json", paths: ["/mnt/nvme0"]);
```

`ViewNVME` holds a key table of up to `keyTableLimit` bytes, and without one, counts, reads, samples, MaxSim and hinted searches answer `Status.Unsupported`.
`LoadNVME` takes the same arguments and opens a manifest writable for `Refine`.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#residency).

## Serialization

The path extension picks the layout: a `.safegraphs` path is one monolith, and a `.safegraphs.json` path is a manifest cataloging many.

```csharp
await index.Deferred(pool).Save("index.safegraphs");                        // Or: index.On(pool).Save(path)

DenseMetadata metadata = DenseIndex.MetadataRead("index.safegraphs", pool);  // Geometry without loading

using DenseIndex restored = DenseIndex.LoadRAM("index.safegraphs", executor: pool); // Checkpoint freezes the geometry
using DenseIndex served = DenseIndex.ViewRAM("index.safegraphs");                   // Mapped in place, read-only

Monolith buffer = index.On(pool).SaveBuffer(arena);                         // Or one monolith in memory
using DenseIndex copied = DenseIndex.LoadRAMBuffer(buffer.Bytes, executor: pool);
```

`DenseMetadata` holds the four fields a checkpoint froze, so the placement and `ValuesPerKey` stay the constructor's to set.
A monolith reports its `Length` as a `long`, and one past 2 GiB refuses to expose its `Bytes` as one run of memory with `Status.Overflow`.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#serialization).

## Receivers & Deferred Calls

The receiver chooses where a verb runs, and the verb stays the same.
Called on the index, a verb runs on the caller's own thread, single-threaded on RAM and on the handle's device and default stream on VRAM.
On `index.On(executor)` it blocks on that executor.
On `index.Deferred(executor)` it submits there and answers a `Deferred<TResult>` at once.

```csharp
Matches local = index.Search(queries, wanted: 10, arena);                 // The caller's thread
Matches pooled = index.On(pool).Search(queries, wanted: 10, arena);       // Blocking, on the pool
Matches awaited = await index.Deferred(pool).Search(queries, 10, arena);  // Or: .Wait() in place of await
```

A `Deferred<TResult>` owns its outcome and the pins on every input it passes the library until the call is final, and uses its index and arena exactly as a blocking call does, so `Wait()` answers the same view a blocking call would, over the same arena.
`Status` reads `Status.Deferred` until then, `Wait()` blocks and answers the result or raises the failure, and `await` polls `Status` through 16 `Task.Yield` turns and then every millisecond, so no thread is parked on the call.
Verbs that produce nothing answer a plain `Deferred`, as `Task` stands beside `Task<TResult>`.

```csharp
using Deferred<Matches> call = index.Deferred(pool).Search(queries, wanted: 10, arena);
if (call.Status == Status.Deferred)
{
    // other work
}
Matches matches = await call;                                       // Or: call.Wait()
```

Waiting again answers the same result or raises the same failure.
A deferred call has one owner at a time, which polls, waits and disposes it; the binding takes no lock around it.
Disposing a call nobody waited for waits for it, discards what it produced, and lets its arena serve the next call.
One left unfinished and unreachable keeps its outputs and pins alive until a collection finds it final, rather than freeing memory the library still writes.
Disposing an index or an arena that a deferred call names waits for that call first.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#receivers--deferred-calls).

## Executors

An executor owns host threads or device streams, and there is one factory per C constructor, each taking only what its hardware has:

```csharp
using Executor threads = Executor.ForRAM(threads: 8);                                 // Zero derives 7/8 of the cores
using Executor domains = Executor.ForRAM(memoryDomains: [0, 1], threads: 16);         // Threads across two NUMA nodes
using Executor streams = Executor.ForVRAM(scratchLimit: 1 << 30);                     // One stream per device
using Executor devices = Executor.ForVRAM([0, 1], streams: cudaStreams);              // Your streams, one per device
using Executor uring = Executor.ForNVME(threads: 4, nvmeClass: NVMEClass.LinuxUring); // io_uring or refused

threads.Drain(Mood.Spinning);                                          // Waits out the holding call, then keeps spinning
```

`ForVRAM` has no thread count, since a single host thread drives one stream per device.
Its devices are positions in `Library.GPUDevices`, and `Names.DeviceFromName("rocm:0")` reads one position from its vendor's name for the device.
`ForNVME` submits through the `NVMEClass` it names, opened exactly or refused, while `null` tries io_uring, then AIO, then blocking reads.
Handles stay freely concurrent, so a caller wanting genuine concurrency gives each thread its own executor.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#executors).

## Arenas

Every output whose length only the call knows lands in an `Arena` you pass, and the verb answers a view over it without copying.
An arena of an executor names its residency, and `new Arena()` makes host pages for the calling thread.
`new Arena(executor, Residency.RAM)` makes host memory, page-locked for a GPU executor, whose calls copy their outputs there before they are final, and `Residency.VRAM` leaves them on the device.
A view ends at its arena's next call or disposal, and an arena stays readable after its executor is disposed.

```csharp
using Arena arena = new(pool, Residency.RAM);                      // new Arena() is host pages for the calling thread
foreach (RowsView batch in batches)
{
    Matches matches = index.On(pool).Search(batch, 10, arena);   // Rewinds: the last batch's matches are gone
    foreach (double distance in matches[0].Distances) total += distance;
}

using Arena found = new(), fetched = new();                        // Two live results, two arenas
Matches nearest = index.Search(query, 10, found);
foreach (Key key in nearest[0].Keys)
{
    Rerank(key, index.Get<F32>(key, fetched));
}
```

An arena's `Residency` says where it lives, and views over CUDA or ROCm device memory refuse every host read with `Status.Device`.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#arenas).

## Errors

Every failure arrives as a `StatusException` holding a `Status`, one enumerator per `usearch_status_*_k`, such as `ShapeMismatch`, `IO`, `Unsupported`, or `InvalidArgument`.
Width and geometry checks belong to the library, which sees every row view's `columns`; the binding checks only what the C interface cannot see, like a key count against the rows it accompanies or a negative `wanted`.

The closed sets spell themselves through the library's own name tables, so a message reads `usearch: shape-mismatch: ...` and parsing user text never restates a table:

```csharp
string spelled = Status.ShapeMismatch.Name();          // "shape-mismatch"
bool known = Names.TryParse("bf16", out DType dtype);
```

The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#errors).

## Left Unbound

- __Progress steps.__
  A `progress` delegate hears a batch verb after each of the ten slices the C interface derives, since the binding leaves `steps` at zero.
- __Deferred cursors and streams.__
  `Cursor` and `SearchStream` pull blocking, so a `DenseIndexDeferredOn` lacks them.
- __Constructors on receivers.__
  The constructors address no index yet, so no receiver offers them; the ones the C interface lets fan out take an `executor` argument and run on the caller's thread without one.
- __Arrow converters.__
  The Arrow converters of `c/usearch/arrow.h`, which view an Arrow column as an input and export an arena's output as one.
- __Version numbers and class names.__
  `usearch_version` stays unbound, as `Library.Version` answers the version as text, and CPU and GPU classes spell themselves through `Name()` but read no spelling back.

## Design

- __A thin layer over the C ABI.__
  Every name follows `c/usearch/`: a C verb `usearch_dense_<verb>` is a `<Verb>` method here, and enums mirror C enums, never strings.
- __The receiver chooses, the verb stays.__
  The index runs a verb on the calling thread, `On(executor)` blocks on an executor, and `Deferred(executor)` submits it, all with the same arguments.
- __Deferred calls use the language's own idioms.__
  `Status` polls through `usearch_outcome_status`, `Wait()` blocks through `usearch_outcome_wait`, and `await` polls `Status` between yields and 1 ms sleeps.
- __No life of its own.__
  The binding starts no threads and keeps no queues; releasing a `Deferred` rides `Dispose` and `using`, which waits for the call first.
- __Arenas belong to the caller and are reused, never shared.__
  Every output whose length scales with the call lands in an arena the caller passes, and a view ends at the arena's next call.
- __C decides.__
  The binding forwards every status the library answers and checks only what the library cannot see, like a key run as long as the rows it accompanies.
- __Nothing costs anything until it is used.__
  Submitting a call allocates nothing, and an arena allocates only when a call writes into it.
- __Blocking calls stay on the stack.__
  A blocking call keeps its outputs on the stack and answers a view by value; a deferred one allocates its handle and one pinned outputs struct.
- __Callbacks never raise.__
  A `predicate` or `progress` delegate runs on the engine's threads and must not throw; an exception escaping one terminates the process.

### Interop

Every entry point is declared with `[LibraryImport]`, so the marshalling stubs are source-generated and compiled in rather than reflected at runtime, and the assembly stays trimmable and ahead-of-time compilable.
Every verb takes one argument struct, as the C interface does, and holds a reference on each `SafeHandle` the struct names for the length of the C call, so a finalizer can never free a handle out from under a running verb, and the free of one a deferred call still names waits for that call.
