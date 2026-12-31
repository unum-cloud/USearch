# USearch for Java

The Java SDK binds the flat C interface in `c/usearch/` through the FFM API, so it compiles no JNI shim and ships no native artifact of its own to cross-compile.
It exposes dense, sequence, shape and geospatial indexes, every verb a downcall into the pre-instantiated `libusearch_shared`, and Kotlin and Scala call it directly.

## Installation

Java 25 or newer is required, and the runtime needs `--enable-native-access` for the module or class path the SDK loads from.
Gradle is the recommended route, since Maven Central does not hold the native builds; this Groovy script downloads a "fat JAR" holding builds for Linux, Windows, macOS, and Android:

```groovy
repositories {
    mavenCentral()
    flatDir { dirs 'lib' }
}

task downloadUSearchJar {
    doLast {
        def usearchVersion = '3.0.0-rc.1'
        def usearchUrl = "https://github.com/unum-cloud/USearch/releases/download/v${usearchVersion}/usearch-${usearchVersion}.jar"
        def usearchFile = file("lib/usearch-${usearchVersion}.jar")
        usearchFile.parentFile.mkdirs()
        if (!usearchFile.exists()) {
            new URL(usearchUrl).withInputStream { source -> usearchFile.withOutputStream { it << source } }
}
}
}

compileJava.dependsOn downloadUSearchJar

dependencies {
    implementation name: 'usearch', version: '3.0.0-rc.1', ext: 'jar'
}
```

Gradle drives CMake for the engine, so building from source needs nothing else, and `-PusearchPrebuilt` points the suites at an engine CMake already built:

```sh
gradle clean build                                    # engine, SDK, and the Java, Kotlin and Scala suites
gradle -PusearchPrebuilt=$PWD/build_release test      # against a library built beforehand
```

The SDK looks for the shared object on the system library path first, which a locally built tree offers, and otherwise extracts the platform's copy packaged inside the JAR to a temporary directory.

The JAR holds the default selection: the `bf16`, `u1x8`, `i8` and `e4m3` dense types, and no sequence, shapes or geospatial member, which answer `Status.UNSUPPORTED`.
A source build compiles more when the environment names them at its first configure, as `USEARCH_SEQUENCE_METRICS="utf8-containment" gradle build` does, through the lists [the build controls](../cmake/README.md#library-contents) name.
`Types.denseDTypesCompiled()`, `shapesMetricsCompiled()`, `shapesDTypesCompiled()`, `sequenceMetricsCompiled()` and `geospatialRelationsCompiled()` report what the loaded library holds, as masks.

### Source Layout & Imports

One source file mirrors one header.
`Types.java` holds the shared vocabulary: `Key`, `Status`, `DType`, `Residency`, `Traversal`, `Executor`, `Arena`, `Mood`, `Deferred`, `StatusException`, `RowsView`, and the arena-backed `Matches` and `Monolith`.
`DenseIndex.java` holds the dense modality: the index itself, its `On` and `DeferredOn` receivers, `DenseOptions`, `DenseMetric`, `DenseMetadata`, `DenseIndexDescription`, `DenseReachability`, `DenseTraversalStats`, the `Dense*Config` knobs, the arena-backed `DenseVectors`, `DenseProducts` and `DenseBatch`, and the `DenseCursor` and `DenseSearchStream` scans.
`DenseCalls.java` writes each verb's body once, and the index, `On` and `DeferredOn` each run it blocking or deferred.
`SequenceIndex.java`, `ShapesIndex.java` and `GeospatialIndex.java` carry the other modalities, `Tape.java` the ragged batch the first two take, and `BasicCalls.java` the verbs all three spell alike.
`Library.java` loads the shared object and links every verb against it.
Both vocabularies are nested types, and a nested type imports directly, so every call site below spells the bare name:

```java
import cloud.unum.usearch.DenseIndex;
import cloud.unum.usearch.DenseIndex.DenseMetric;
import cloud.unum.usearch.DenseIndex.DenseOptions;
import cloud.unum.usearch.DenseIndex.DenseSearchConfig;
import cloud.unum.usearch.Types.Arena;
import cloud.unum.usearch.Types.Deferred;
import cloud.unum.usearch.Types.Executor;
import cloud.unum.usearch.Types.Key;
import cloud.unum.usearch.Types.Matches;
import cloud.unum.usearch.Types.Residency;
import cloud.unum.usearch.Types.RowsView;
import cloud.unum.usearch.Types.DType;
```

## Quickstart

Build an angular `bf16` index of 3-dimensional vectors in RAM, insert two vectors, and search on the calling thread, then on an executor:

```java
public class Main {
    public static void main(String[] arguments) {
        DenseOptions options = new DenseOptions().dimensions(3).metric(DenseMetric.ANGULAR).quantization(DType.BF16);
        try (Executor pool = Executor.forRAM(new int[0], null, 0);
                Arena arena = new Arena(pool, Residency.RAM);
                DenseIndex index = DenseIndex.initRAM(options, new int[0])) {

            index.reserve(100); // Optional capacity hint; inserts grow on demand
            index.insert(
                new Key[] {Key.of(42), Key.of(43)},
                RowsView.of(new float[] {0.1f, 0.2f, 0.3f, 0.3f, 0.2f, 0.1f}, 3));

            RowsView query = RowsView.of(new float[] {0.1f, 0.2f, 0.3f}, 3);
            Matches matches = index.search(query, 10, arena);            // the calling thread
            matches = index.on(pool).search(query, 10, arena);           // the same verb, on an executor
            for (int rank = 0; rank < matches.count(0); ++rank) {
                System.out.println(matches.key(0, rank) + " at " + matches.score(0, rank));
}
}
}
}
```

## Dense Indexes

`DenseIndex` holds the modality's options, metric, telemetry and per-call settings as nested types.

### Rows & DTypes

Every verb is a batch over strided matrices, so a memory-mapped dataset reaches the index with no reshape and no copy, and a single vector is a one-row matrix.
`RowsView` views a `MemorySegment`: a heap one, which the array factories wrap, or a native one for a memory-mapped dataset.
The scalar type of the input is independent of the stored quantization, and the library converts on ingest.

```java
RowsView packed = RowsView.of(new float[] {0, 1, 1, 0}, 2);
RowsView padded = RowsView.strided(MemorySegment.ofArray(slab), rows, 768, 4096, DType.I8);
RowsView mapped = RowsView.of(channel.map(MapMode.READ_ONLY, 0, size, java.lang.foreign.Arena.ofAuto()), 768, DType.U8);
RowsView direct = RowsView.of(MemorySegment.ofBuffer(buffer), 768, DType.F32);
```

A heap segment is copied across the boundary for the duration of one call, since holding the JVM's own storage in place would stall every collector thread for as long as the batch runs.
A native segment is addressed in place with no copy at all, which is the argument to reach for when a batch is large.
A segment over a direct `ByteBuffer` captures the buffer's position and limit once, so moving the buffer later cannot widen what a call reads.

Quantization kinds run from the widest dynamic range down: `BF16`, the default, `F16`, `E5M2`, `E4M3`, `E3M2`, `E2M3`, `I8`, `I4X2`, `U8`, `U4X2`, `U1X8`; `F64` and `F32` cross as inputs and outputs only.
Sub-byte kinds count logical dimensions, so sixteen `U1X8` dimensions occupy two bytes per row.

### Search

Every ranked verb answers its `Matches`, read in place out of the arena: a queries-by-`columns` matrix of keys, the scores positionally paired with them, and one match count per query.
The wanted count is the "k" in kANN and bounds `columns`, the row width of both matrices the call wrote, and a recall sweep reuses one arena across every point, so it allocates once.
`count`, `key` and `score` all address one query by its position, so no call site multiplies out an offset of its own, and slots past a query's count hold memory the engine never wrote and are refused.

The breadth of the candidates rides each call rather than the handle, which lets a recall sweep run against one immutable index with no mutation between points.
Every verb with knobs beyond its inputs has a bare form and one taking its `Dense*Config`, named after the C structure it fills.
`Traversal.WALK`, the default, walks the graph, and `Traversal.SCAN` scores every entry published when the query's scan starts, exactly, on RAM and NVMe handles.
A `DenseTraversalStats` passed to a config is overwritten with what the walk reported, so one reading always belongs to one call.

```java
DenseTraversalStats stats = new DenseTraversalStats();
index.on(pool).insert(keys, vectors, new DenseInsertConfig().expansionFactor(256));
Matches matches = index.on(pool).search(queries, 10, arena);
matches = index.on(pool).search(queries, new DenseSearchConfig(10).expansionFactor(64).stats(stats), arena);
matches = index.on(pool).search(queries, new DenseSearchConfig(10).traversal(Traversal.SCAN), arena);
System.out.println(stats.computedDistances() + " distances computed by the wider search");
```

### Filtered Search

A `java.util.function.Predicate<Key>` on the search, multiply and MaxSim configs decides which candidate keys a walk may report, and a `Progress` on every long verb hears its advance and cancels it by answering false, which the call reports as `Status.CANCELLED`.
An insertion is all-or-nothing, so its progress handler cannot cancel it.
Each runs as an upcall straight into your object, the predicate on the executor's threads together and the progress handler never concurrently.
Neither may throw: an exception escaping a callback terminates the process.
A `Predicate<Key>` answers one key at a time, asked as candidates are scored, while a `BatchPredicate` answers an array of keys into an array of admissions, each starting as `false`, and is asked once per traversal round, for a handler that pays per call, such as a lookup in an external database.
`predicate(batch, PredicateCost.CHEAP)` asks it as candidates arrive instead.

```java
DenseSearchConfig filtered = new DenseSearchConfig(10).predicate(key -> allowed.contains(key));
DenseSearchConfig looked = new DenseSearchConfig(10).predicate((keys, admissions) -> database.admit(keys, admissions));
DenseSearchConfig watched = new DenseSearchConfig(10).progress((completed, total) -> !cancelRequested());
index.save("index.safegraphs", (completed, total) -> { bar.set(completed, total); return true; });
```

### Retrieval and Streaming

`get` returns every vector the key holds, however many there turn out to be, at the natural width of the kind asked for, with the `columns` and `strideBytes` the library reported.

```java
DenseVectors every = index.get(Key.of(42), DType.F32, arena);
float[] values = every.segment().toArray(ValueLayout.JAVA_FLOAT);
```

A cursor walks the index contents, reading each shard's publication watermark as it enters that shard, so an entry once passed is never revisited.
Without start keys it yields every entry as stored, and `cursor(starts...)` yields the starts' own entries first, then the entries those link to breadth-first, each once.
Each pull writes up to a wanted count of keys into the arena, and `nextLinks` the keys each links to beside them; the vectors themselves come from `get`.
The cursor keeps no executor: a pull on it runs on the calling thread, and one through `cursor.on(executor)` blocks on that executor.
An index's `close()` releases its memory and files at once and makes every later call on it and on its cursors fail with `Status.UNINITIALIZED`, while the cleaner frees the small handle left once the index and its cursors are unreachable.

```java
try (DenseCursor cursor = index.cursor()) {
    for (DenseBatch batch = cursor.on(pool).nextLinks(1024, arena); batch.written() != 0;
            batch = cursor.on(pool).nextLinks(1024, arena)) { // each pull names its executor
        export(batch);
    }
}
```

A search stream is a resumable best-first traversal of one query row, so a caller that post-filters aggressively pulls until satisfied instead of guessing "k" upfront; no engine residency implements it yet, so the engine answers `Status.UNSUPPORTED`.

```java
try (DenseSearchStream stream = index.on(pool).searchStream(query)) {
    Matches next = stream.next(16, arena);
}
```

### Sampling

`sample` draws keys around a focus, each hanging from a shown or earlier draw, and places them in three dimensions beside the keys already shown, so a view grows one connected sample as it zooms.

```java
Sample drawn = index.on(pool).sample(
        256, arena, new DenseSampleConfig().shown(shown, shownCoordinates).focus(near).seed(42));
float x = drawn.coordinate(0, 0);
```

### Refinement

Refinement re-selects the neighbors of every stored entry against the finished graph, improving edges that were chosen when the graph around them was still incomplete.
It is a build step rather than a repair: a cheap insertion pass followed by one refinement reaches a better graph, in less total time, than a single expensive insertion pass, so a wide expansion factor belongs here rather than in `insert`.
It answers a `RefineReport` of the nodes re-selected and changed, the islands found and reconnected, the neighborhoods re-stitched with the links added and dropped, the `verdict`, and the `opening` and `reachability` audits around the round.
A caller loops until the `verdict` is no longer `RefineVerdict.IMPROVED`.

```java
DenseRefineConfig wide = new DenseRefineConfig().expansionFactor(256);
while (index.on(pool).refine(wide).verdict() == DenseIndex.RefineVerdict.IMPROVED) {}
```

A `DenseRefinePlan` passed in the config makes a round resumable: a cancel from the progress handler answers `Status.CANCELLED` and leaves the plan open, the next `refine` naming it continues where the cancel came, and `plan.phase()` reports where the last call stopped.
`refinePlanFinish` on the receiver ends it with the whole plan's report, blocking or deferred, and reopens the index to insertions.
A finish refused by a busy executor leaves the plan live for another try, and a plan dropped open reopens the index once the collector frees it.
On a loaded NVMe index, `memoryLimit` caps the bytes held for the one part a round rewrites, and a smaller one streams that part's rounds from the drives.

```java
DenseRefinePlan plan = new DenseRefinePlan();
DenseRefineConfig resumable = new DenseRefineConfig().plan(plan).progress((completed, total) -> !paused());
try {
    index.on(pool).refine(resumable);
} catch (StatusException stopped) {
    if (stopped.status() != Status.CANCELLED) throw stopped;
}
RefineReport report = index.on(pool).refinePlanFinish(plan);
```

### Resharding

`reshard` moves the entries of its sources into its targets, keeping their links rather than re-inserting their vectors, then runs a round on every target that took entries.
Several sources into one target among them gather into it, one source into several empty targets cuts it into graph-local parts, and one index as its own only source and target recuts its shards toward the configured placement.
Every index stays yours: a source the targets do not name ends empty and live.
It runs on the receiver's executor, answers a `RefineReport` of its closing rounds, and takes a `DenseReshardPlan` as `refine` takes its plan, which `reshardPlanFinish` ends.

```java
index.on(pool).reshard(new DenseIndex[] {index, shard0, shard1}, new DenseIndex[] {index}, new DenseReshardConfig());
index.on(pool).reshard(new DenseIndex[] {index}, new DenseIndex[] {left, right}, new DenseReshardConfig().seed(7));
index.on(pool).reshard(
        new DenseIndex[] {index}, new DenseIndex[] {index},
        new DenseReshardConfig().memoryDomains(new int[0]).shardCapacity(10_000_000));
```

### Sparse Multiplication

`multiply` is the linear-algebra sibling of `search`: it reports every pair the traversal scored rather than only the nearest, as a ragged product with one run of pairs per left row, in traversal order.
It runs on the inner-product kinds alone, and a non-zero wanted count keeps the first pairs each row's walk scored.
The keys, products and per-row offsets all land in the arena, so a steady loop allocates none.

```java
DenseProducts products = index.on(pool).multiply(left, arena);
for (int row = 0; row < products.queries(); ++row) {
    for (long rank = 0; rank < products.count(row); ++rank) {
        System.out.println(products.key(row, rank) + " x " + products.score(row, rank));
}
}
```

### Late Interaction

`maxsim` scores multi-row queries against multi-vector documents: every query row takes its best match within a key, and those maxima sum to that key's score.
A document is one key holding its token rows, so `valuesPerKey` bounds how many rows share a key and the wanted count is the "k" over documents rather than over rows.
Every query holds the same number of rows, so a padded token batch applies as is.
Each query's keys land largest score first in the same ragged `DenseProducts` that `multiply` returns, and a wanted count of zero keeps every key the query scored.

```java
DenseOptions tokens = new DenseOptions().dimensions(128).metric(DenseMetric.INNER).valuesPerKey(512);
try (DenseIndex index = DenseIndex.initRAM(tokens, new int[0])) {
    DenseProducts documents = index.on(pool).maxsim(queryTokens, 32, 10, arena);
    for (long rank = 0; rank < documents.count(0); ++rank) {
        System.out.println(documents.key(0, rank) + " scores " + documents.score(0, rank));
    }
}
```

It runs on the inner-product kinds alone, since a maximum over logits is what late interaction sums; a graph frozen under a distance kind reports `Status.CONFIG_MISMATCH`.

### Introspection

Count and test a key, describe the index, audit how much of its graph a search reaches, and print the library's version and kernels:

```java
long entries = index.count(Key.of(42));
boolean present = index.contains(Key.of(42));

DenseIndexDescription description = index.describe();
DenseReachability reachability = index.health();
System.out.println(reachability.reachable() + " of " + reachability.audited() + " entries reachable");
System.out.println(Types.version() + " built for " + Types.capabilitiesCompiled() + ", here " + Types.capabilitiesAvailable());
```

`describe` reports the frozen `DenseMetadata` with the size, capacity, memory usage and dispatched capabilities in one call.
`health` audits how much of the graph a search reaches from its landmarks; entries it misses stay unfound until a `refine` re-links them.
`Types.capabilitiesCompiled` lists the hardware capabilities the linked binary was compiled with, and `Types.capabilitiesAvailable` those the current machine offers.

## Sequence Indexes

A sequence index searches proteins, DNA, RNA and UTF-8 text, each under the metric made for it.
Variable-length entries cross as a `Tape`, the Apache Arrow layout: elements end to end and one more offset than entries, which `Tape.ofStrings` and `Tape.ofBytes` pack and `Tape.of` wraps a native segment in place:

```java
try (Executor pool = Executor.forRAM(new int[0], null, 0);
        SequenceIndex words = SequenceIndex.initRAM(
                new SequenceOptions().metric(SequenceMetric.UTF8_CONTAINMENT), new int[0]);
        Arena arena = new Arena(pool, Residency.RAM)) {
    Key[] keys = {Key.of(1), Key.of(2), Key.of(3)};
    words.on(pool).insert(keys, Tape.ofStrings("Kitten", "Sitting", "Mitten"));
    Matches matches = words.on(pool).search(Tape.ofStrings("SITTING"), 1, arena);
    SequenceKeyStats stats = words.count(Key.of(2));
    System.out.println(matches.key(0, 0) + " at " + matches.score(0, 0) + ", " + stats.totalBytes() + " bytes");
}
```

| Metric              | Sequences   | Score                             | Default costs                |
| :------------------ | :---------- | :-------------------------------- | :--------------------------- |
| `PROTEIN_ALIGNMENT` | proteins    | global alignment with linear gaps | BLOSUM62, gap 7              |
| `DNA_OVERLAP`       | DNA and RNA | shifted overlap ¹                 | transitions at half ², gap 2 |
| `UTF8_CONTAINMENT`  | UTF-8 text  | missing windows ³                 | none                         |

> ¹ Also as the reverse complement.
> ² A transition costs half a transversion.
> ³ The share of the query's windows the stored side lacks, case-folded.

`SequenceOptions.costs` takes a `SequenceCosts`, 256 × 256 similarities between raw bytes with a gap cost; `null` keeps the metric's own, and a containment refuses any.
`SequenceOptions.sketchBytes` sets the bytes of the sketch in front of each stored sequence, a multiple of four, where zero takes the metric's default of 512 for protein alignment and UTF-8 containment.
A DNA overlap keeps no sketch and refuses any.
Inputs are raw bytes, which the library folds into classes itself, so there is nothing to pack.
A checkpoint records the classes and costs, so loads and views take none.
Stored sequences read back folded: packed class codes for proteins, class bytes for DNA, and case-folded UTF-8 for text.
`get` writes a key's sequences into an arena as a `Tape`, and `count` reports a key's total and largest byte lengths.
`SequenceMetric.fromName` reads back the spelling `toString` gives, refusing any other with `Status.INVALID_ARGUMENT`.
The verbs, receivers, plans and reports are the dense ones: `refine`, `reshard` and their `SequenceRefinePlan` and `SequenceReshardPlan`, cursors and `sample`, all reporting through `RefineReport` and `DenseTraversalStats`.

## Shape Indexes

A shape index searches 3D point clouds of any size, like molecules and conformers, invariant to rotation and translation, and the unordered kinds to reflection and point order too.
Its tape holds points end to end, `x`, `y` and `z` interleaved, with offsets that count points:

```java
try (Executor pool = Executor.forRAM(new int[0], null, 0);
        ShapesIndex molecules =
                ShapesIndex.initRAM(new ShapesOptions().metric(ShapesMetric.HAUSDORFF), new int[0]);
        Arena arena = new Arena(pool, Residency.RAM)) {
    Tape atoms = Tape.ofPoints(new float[] {0, 0, 0, 1.1f, 0, 0}, new float[] {0, 0, 0, 1.5f, 0, 0, 0, 1.5f, 0});
    molecules.on(pool).insert(new Key[] {Key.of(1), Key.of(2)}, atoms);
    Tape stored = molecules.on(pool).get(Key.of(2), DType.F32, arena);
    System.out.println(stored.count() + " entry of " + stored.points(0).length / 3 + " points");
}
```

The metrics are Chamfer, Hausdorff, Gromov-Wasserstein, Wasserstein-Procrustes and Warping-Procrustes, over `F16` or `F32` storage, whatever scalar the points arrive in, and `ShapesMetric.fromName` reads one back from its spelling.
`PROTEIN_SUPERPOSITION` and `RNA_SUPERPOSITION` compare ordered backbones, tell mirror images and reversed chains apart.
A non-zero `points` freezes every shape's point count.
`get` converts each shape to the scalar it is asked for and returns it in its inserted pose, and `count` reports a key's total and largest point counts.

## Geospatial Indexes

A geospatial index searches observations on and above the Earth, like photos, video frames and sensor fixes.
An `Observation` is the library's own eleven doubles; a field no device recorded stays NaN, which only widens the tests that read it, and `Observation.at` fills every field but the position that way:

```java
try (Executor pool = Executor.forRAM(new int[0], null, 0);
        GeospatialIndex places = GeospatialIndex.initRAM(new GeospatialOptions(), new int[0]);
        Arena arena = new Arena(pool, Residency.RAM)) {
    Observation[] stops = {
        Observation.at(51.5308, -0.1238), Observation.at(51.5320, -0.1233), Observation.at(51.5033, -0.1196)
    };
    places.on(pool).insert(new Key[] {Key.of(1), Key.of(2), Key.of(3)}, stops);
    Observation[] station = {Observation.at(51.5308, -0.1238)};
    DenseProducts nearby = places.on(pool).within(station, GeospatialRelation.NEAR, new Tolerance(500, 0), arena);
    System.out.println(nearby.count(0) + " stops within 500 m");
}
```

`within` reports every entry the relation admits inside the radius, however many, while `search` ranks the `wanted` nearest, a zero `Tolerance.metres` ranking by distance alone.
The relation is an argument of each call: `NEAR` widens the radius by both positions' accuracies, `SEES` and `SEEN` test the view cones, and `VISIBLE` needs the terrain `GeospatialOptions.terrain` passes, refusing without one.
`get` returns a key's observations within the stored rounding.

## Keys

A `Key` is sixteen opaque bytes rendered as a lowercase dashed UUID, so `Key.of(42)` prints as `00000000-0000-0000-0000-00000000002a`.
Those sixteen bytes are a `java.util.UUID`'s two big-endian longs, so `toUUID` and `fromUUID` convert without reordering anything.
`Key.parse` takes thirty-two hexadecimal digits with dashes anywhere or nowhere, in either case, and `Key` orders its bytes unsigned, where `UUID.compareTo` reads the same two longs as signed.

```java
Key key = Key.of(42);
Key parsed = Key.parse("00000000-0000-0000-0000-00000000002a");
Key adopted = Key.fromUUID(UUID.randomUUID());
long identity = key.toLong();
```

The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#keys).

## Residency

Where the payload lives is the constructor's name, so a residency an index lacks has no constructor to call.
Each takes only the placement its own hardware has, as memory domains, devices or paths, and an empty list derives the placement, except of devices, which a VRAM index always names.

```java
DenseIndex inRAM = DenseIndex.initRAM(options, new int[] {0, 1});             // one graph per socket
DenseIndex inVRAM = DenseIndex.initVRAM(options, new int[] {0, 1, 2, 3});     // sharded, never replicated
DenseIndex copied = DenseIndex.loadRAM("index.safegraphs", pool, new int[0], null, 0, 0, 0, null);
DenseIndex uploaded = DenseIndex.loadVRAM("index.safegraphs", gpu, new int[] {0}, null, 0, 0, 0, null);
DenseIndex mapped = DenseIndex.viewRAM("index.safegraphs");
DenseIndex served = DenseIndex.viewNVME("index.safegraphs.json", disks, new String[] {"/mnt/nvme0"}, null, 1L << 30);
```

The `load` family takes the executor its read fans out over, or `null` for the calling thread.
`viewNVME` holds a key table of up to as many bytes as its last argument names, and with zero, counts, reads, samples, MaxSim and hinted searches answer `Status.UNSUPPORTED`.
`loadNVME` takes the same arguments and opens a manifest writable for `refine`.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#residency).

## Serialization

The path extension picks the layout: a `.safegraphs` path is one monolith, and a `.safegraphs.json` path is a manifest cataloging many.

```java
index.on(pool).save("index.safegraphs");
DenseIndex loaded = DenseIndex.loadRAM("index.safegraphs");

DenseMetadata described = DenseIndex.metadataRead("index.safegraphs", pool);

Monolith monolith = index.saveBuffer(arena);
DenseIndex copied = DenseIndex.loadRAMBuffer(monolith.segment());
```

Only the call can size a monolith, so `saveBuffer` lands it in an arena, and `segment` reads it in place.
`DenseMetadata` holds the four fields a checkpoint froze, so the placement and `valuesPerKey` stay the constructor's to set.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#serialization).

## Receivers & Deferred Calls

The receiver chooses how a call completes, and the verb stays the same.
`DenseIndex` runs a verb on the caller's thread, `index.on(executor)` answers an `On` whose verbs block on that executor, and `index.deferred(executor)` answers a `DeferredOn` whose verbs submit there and answer a `Deferred`.
A `Deferred` owns its outcome, its argument structure and its inputs until the call is final; `status` polls without blocking, and `join` blocks, then answers or raises.
It uses the index, executor and arena it names exactly as a blocking call does, and `join` answers the same view a blocking call would, over that arena.

```java
try (Arena arena = new Arena(pool, Residency.RAM);
        Deferred<Matches> call = index.deferred(pool).search(queries, 10, arena)) {
    if (call.status() == Status.DEFERRED) {
        // other work
}
    Matches matches = call.join();    // valid until the next call given `arena`
}
```

The first `join` frees the outcome and keeps what it answered or raised, so a later `status` or `join` repeats it; only a closed `Deferred` raises `IllegalStateException`.
Closing an unfinished `Deferred` waits for the call before freeing what it passed, so a native slab passed to one must stay open until then.
Dropping one never blocks the collector: what it passed stays reachable until the call is final, and only then is it freed.
One thread owns a `Deferred` at a time: it takes no lock, so polling, joining and closing one from two threads at once is a race, and handing it over through a queue or a future is safe.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#receivers--deferred-calls).

## Executors

An executor owns the host threads or device streams a fanned-out verb runs on, while the index itself runs a call on the calling thread.
There is one factory per C constructor, and each takes every argument its C twin takes:

```java
Executor.forRAM(new int[] {0, 1}, null, 16);                             // two NUMA nodes, sixteen workers
Executor.forRAM(new int[0], CPUClass.INTEL_HASWELL, 0);                  // ceiling at Haswell
Executor.forVRAM(new int[] {0, 1, 2, 3}, null, new MemorySegment[0], 0); // four devices, one stream each
Executor.forNVME(new String[] {"/mnt/a", "/mnt/b"}, null, 8, null);      // two drives, eight submission rings
Executor.forNVME(new String[0], null, 8, NVMEClass.LINUX_URING);         // io_uring or refused
```

`forNVME` takes an `NVMEClass` to submit through, opened exactly or refused, while `null` tries io_uring, then AIO, then blocking reads.
`forVRAM` takes no thread count, and opens one stream per device or adopts your own CUDA or HIP streams or Metal command queues, one per device.
Its devices are positions in `Types.gpuDevices()`, and `Types.deviceFromName("rocm:0")` reads one position from its vendor's name for the device.
Handles may be shared across threads, and every call references the index it names through the FFM scope its handle lives in, so an index's `close()` waits out the calls running on it, deferred ones included.
An index, executor, arena or deferred call the program drops without closing is released once it is unreachable, and never while a call naming it is unfinished.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#executors).

## Arenas

Every output whose length only the call knows lands in an `Arena` you pass, and the verb answers a view over it without copying.
An arena of an executor names its residency, and `new Arena()` makes host pages for the calling thread.
`new Arena(executor, Residency.RAM)` makes host memory, page-locked for a GPU executor, whose calls copy their outputs there before they are final.
A slice or segment an accessor returned is valid only until the arena's next call, and closing the arena closes every view's segments, so reading one then throws `IllegalStateException`.

```java
try (Arena arena = new Arena(pool, Residency.RAM)) {
    for (RowsView batch : batches) {
        Matches matches = index.on(pool).search(batch, 10, arena);    // rewinds: last batch's matches are gone
        total += matches.score(0, 0);
    }
}
try (Arena found = new Arena(); Arena fetched = new Arena()) {       // two live results, two arenas
    Matches hits = index.search(query, 10, found);
    for (int rank = 0; rank < hits.count(0); ++rank) {
        rerank(hits.key(0, rank), index.get(hits.key(0, rank), DType.F32, fetched));
    }
}
```

Every result is a host view, so `new Arena(executor, Residency.VRAM)` refuses with `Status.DEVICE` memory the host may not read, as that of CUDA and ROCm devices, while Apple's shared memory passes.
Closing an arena waits for the deferred calls naming it, and joining one of them afterwards throws `IllegalStateException`.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#arenas).

## Errors

Every failure is an unchecked `StatusException`, since nearly every verb can report one, and its `status()` is a `Status` mirroring the C interface's `usearch_status_*_k`.
The SDK checks only what the engine cannot see, such as a key count against a row count, since the C call holds one count; everything else is the engine's status, forwarded, and a code this build cannot name reads as `Status.INVALID_ARGUMENT`, as in C.
`Status.DEFERRED` is the one non-final status, which only a `Deferred` reports before its call is final.
Any verb on a closed executor, arena, cursor or deferred call raises `IllegalStateException` instead, while a closed index answers `Status.UNINITIALIZED`.

```java
try {
    served.insert(keys, vectors);
} catch (StatusException failure) {
    if (failure.status() != Status.READ_ONLY) {
        throw failure;
}
}
```

`Status`, `DType`, `DenseMetric`, `Residency`, `Traversal` and `Mood` hold their C enumerators' values in `code()`, and their `toString` spells the names the C tables own, so nothing is compared as a string.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#errors).

## Left Unbound

`cursor` and `searchStream` pull one batch at a time, blocking, so a `DeferredOn` lacks them, and constructors address no index yet, so no receiver offers them.
The Arrow converters of `c/usearch/arrow.h` are not bound, since a `Tape` reads an Arrow column's buffers in place and nothing converts a column to or from an input or an output.

## Design

- __A thin layer over the C ABI.__
  Every name follows `c/usearch/`: a C verb `usearch_dense_<verb>` is a camel-cased `<verb>` here, a C type drops `usearch_` and `_t`, and enums mirror C enums, never strings.
  Every wrapper's documentation names the C symbol it calls, or says it is binding-only.
- __The receiver chooses, the verb stays.__
  The index runs a verb on the calling thread, `on(executor)` blocks on an executor, and `deferred(executor)` submits it, all with the same arguments.
- __Deferred calls use the language's own idioms.__
  `status` polls through `usearch_outcome_status`, `join` blocks through `usearch_outcome_wait`, and a `Deferred` is `AutoCloseable`, so Java waits in try-with-resources or on a virtual thread, and Kotlin in `withContext(Dispatchers.IO)`.
- __No life of its own.__
  The binding starts no threads and keeps no queues; releasing a `Deferred` rides try-with-resources, whose `close` waits for the call first, and the collector frees a dropped one only once it is final.
- __Arenas belong to the caller and are reused, never shared.__
  Every output whose length scales with the call lands in an arena the caller passes, and its views end at the arena's next call; closing the arena closes their FFM scope, so a view of a freed arena throws instead of reading freed memory.
- __Nothing costs anything until it is used.__
  Submitting a call allocates nothing, and an arena allocates only when a call writes into it.
- __Blocking calls stay as simple as the language allows.__
  `index.search(queries, 10, arena)` takes no executor, completion or callback and returns its result; nothing about asynchrony reaches a caller who never asks for it.
- __Argument structures live in FFM arenas.__
  A blocking call fills its C argument structure in a confined arena freed on return and takes no lock; a deferred one keeps it in a shared arena until the call is final.

### Kotlin & Scala

The published surface is Java, and both other JVM languages consume it directly, so there is no separate artifact for either.

Nullness is part of the contract.
The package is `@NullMarked`, so a Kotlin caller gets real non-null types across the whole boundary rather than platform types, and the compiler refuses a null where the API does not accept one.
`AutoCloseable` is Kotlin's `use`, and a coroutine waits on a `Deferred` with `withContext(Dispatchers.IO)`:

```kotlin
val index: DenseIndex = DenseIndex.initRAM(DenseOptions().dimensions(2).quantization(DType.BF16), intArrayOf())
index.use {
Arena(pool, Residency.RAM).use { arena ->
    val matches = withContext(Dispatchers.IO) { index.deferred(pool).search(queries, 10, arena).use { it.join() } }
    println(matches.key(0, 0))          // valid until the next call given `arena`, or its close
}
}
```

Scala reads no nullness annotations, so what it gets instead is that the array-based batch verbs take `Array[Key]` and `Array[Float]` with no conversion, since both are JVM arrays already:

```scala
val keys: Array[Key] = Array(Key.of(1), Key.of(2))
index.on(pool).insert(keys, RowsView.of(Array(1.0f, 0.0f, 0.0f, 1.0f), 2))
```
