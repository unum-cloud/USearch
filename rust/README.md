# USearch for Rust

The crate links the pre-instantiated C library and calls the stable C ABI in `c/usearch/` through `extern "C"` declarations, so no index template is instantiated in your build.
It exposes dense, sequence, shape and geospatial indexes, and [docs.rs](https://docs.rs/usearch) documents every symbol.

## Installation

Add the crate to your manifest; it carries the engine's sources rather than a prebuilt library:

```sh
cargo add usearch
```

It needs Rust 1.100 or newer and a C++23 compiler: GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, Xcode 26 or VS 2026; CUDA code needs nvcc 13.5.
Building from source needs CMake 4.3, or 4.4 with CUDA, which `pip install cmake` provides where the system package is older.
CMake builds the engine from the crate's sources and links it as a static archive.
That build compiles the four most common dense storage types, `bf16`, `u1x8`, `i8` and `e4m3`, and an index over any other is refused as `Unsupported`.
It leaves the sequence, shapes and geospatial members out, so those indexes answer `Unsupported` until the environment names them: `build.rs` reads `USEARCH_DENSE_DTYPES`, `USEARCH_SHAPES_METRICS`, `USEARCH_SHAPES_DTYPES`, `USEARCH_SEQUENCE_METRICS` and `USEARCH_GEOSPATIAL_RELATIONS`, as `USEARCH_SHAPES_METRICS="chamfer;hausdorff" cargo build` does.
`dense_dtypes_compiled`, `shapes_metrics_compiled`, `shapes_dtypes_compiled`, `sequence_metrics_compiled` and `geospatial_relations_compiled` report what the linked library holds, as masks.
[NumKong](https://github.com/ashvardanian/NumKong) is a hard dependency rather than a feature: its matrices, scalar types, and traits _are_ this crate's vocabulary, and it supplies the SIMD kernels.

Two features swap the implementation of the C interface the crate links, and naming both is refused:

- `cuda` compiles the CUDA backends in and needs a toolkit at build time, with `USEARCH_CUDA_ARCH` choosing the GPU code, the release set `all` by default.
- `stub` links a brute-force stand-in that answers the same verbs over the standard library alone, with exact search, seconds to build and no submodules, for testing a caller and never for shipping.

A WASI build reads the SDK from `WASI_SDK_PATH` and needs `-C target-feature=+simd128`.
`USEARCH_LIBRARY_DIR` names a directory already holding `libusearch_static.a`, such as the `lib/` of a prefix `cmake --install build_release --component sdk` filled, and skips the CMake build.

## Quickstart

Every batch input is a NumKong matrix of a base pointer, a row count and a byte stride, so a memory-mapped dataset feeds the index with no reshape and no copy.
An index owns entries, an `Executor` owns the threads or streams a call runs on, and an `Arena` holds what a call writes back.

```rust
use usearch::*;

let options = DenseOptions {
    dimensions: 4,
    metric: DenseMetric::Angular,
    quantization: DType::I8,
    ..DenseOptions::default()
};
let index = DenseIndex::init_ram(&options, &[])?;
index.reserve(1_000)?; // Optional capacity hint; inserts grow on demand

let keys = [Key::from(42u64), Key::from(43u64)];
let slab: [f32; 8] = [0.2, 0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.2];
index.insert(&keys, &rows(&slab, 4)?)?;

let executor = Executor::for_ram(ExecutorForRAMConfig::default())?;
let mut arena = Arena::new_in(&executor, Residency::RAM)?;
let query: [f32; 4] = [0.2, 0.1, 0.2, 0.1];
let matches = index.on(&executor).search(&rows(&query, 4)?, 10, &mut arena)?;   // on an executor, into its arena
let mut local_arena = Arena::new()?;
let local = index.search(&rows(&query, 4)?, 10, &mut local_arena)?;             // the calling thread, into host pages
```

Every verb but `clear`, `cursor` and `search_stream` comes from the `DenseVerbs` trait, which `use usearch::*` brings into scope.
`clear` takes `&mut DenseIndex`, since no other call on the handle may overlap it, and `cursor` and `search_stream` open on the index itself, since their pulls name the executor.

## Dense Indexes

A `DenseIndex` holds equidimensional dense vectors, built from `DenseOptions`: `dimensions`, `metric`, the stored `quantization`, and the `connectivity` and `values_per_key` bounds, where zero derives.
Every metric derives from a single inner-product kernel with pre-computed magnitudes; arbitrary metrics belong to the C++ baseline tier, forfeiting the SIMD kernel chains and the magnitude cache both.

- `DenseMetric::Inner` - inner product.
- `DenseMetric::Angular` - cosine distance, over pre-computed magnitudes.
- `DenseMetric::Euclidean` - L2 distance.
- `DenseMetric::Hamming` - bit-level, over `u1x8` vectors alone.
- `DenseMetric::Jaccard` - bit-level, over `u1x8` vectors alone.

### Rows & DTypes

`rows` views a packed slab; a dataset whose rows are padded to a wider pitch passes `MatrixView::from_raw_parts` instead, which takes the byte stride directly.
The scalar type of the input is independent of the stored quantization, so the `f32` slab of the Quickstart lands in an `i8` index with nothing converted beforehand.
The scalar types are NumKong's, so nothing needs re-wrapping to move between the two crates, `f16` and `bf16` included, emulated where the CPU has no native support.

| Rust type                      | `DType`                        |
| :----------------------------- | :----------------------------- |
| `f64`, `f32`                   | `F64`, `F32`                   |
| `bf16`, `f16`                  | `BF16`, `F16`                  |
| `e5m2`, `e4m3`, `e3m2`, `e2m3` | `E5M2`, `E4M3`, `E3M2`, `E2M3` |
| `i8`, `i4x2`                   | `I8`, `I4x2`                   |
| `u8`, `u4x2`, `u1x8`           | `U8`, `U4x2`, `U1x8`           |

Initializing an index with a packed quantization and inserting floating-point vectors quantizes on ingest; the `u1x8` type also lets you pass packed bit-vectors directly.

```rust
use numkong::u1x8;

let options = DenseOptions {
    dimensions: 8,
    metric: DenseMetric::Hamming,
    quantization: DType::U1x8,
    ..DenseOptions::default()
};
let index = DenseIndex::init_ram(&options, &[])?;
let slab = [u1x8(0b0000_1111), u1x8(0b1111_0000)];
index.insert(&keys, &rows(&slab, 8)?)?;
```

An `insert` batch is all-or-nothing and becomes visible at once, and it overlaps safely with concurrent searches on the same handle.

### Apache Arrow

The converters of `c/usearch/arrow.h` view an Arrow column as a verb's input in place, and export what a call wrote into an arena as a column in place, living until the arena's next call or drop:

```rust
struct Exported<'arena>(ArrowExport<'arena>); // the orphan rule asks for a local type to implement `ArrowColumn`

unsafe impl ArrowColumn for Exported<'_> {
    fn schema(&self) -> *const ArrowSchema {
        self.0.schema()
    }
    fn array(&self) -> *const ArrowArray {
        self.0.array().array()
    }
}

let mut arena = Arena::new()?;
let vectors = index.get::<f32>(Key::from(42u64), &mut arena)?;
let column = Exported(vectors.to_arrow()?); // releases its schema and array on drop

let queries = ArrowRows::<f32>::new(&column)?; // the same rows, as a `RowsView`
let mut other = Arena::new()?;
let matches = index.search(&queries, 10, &mut other)?;
```

The export points into its arena, so no verb reaches it while the export lives.
`ArrowRows::new` and `keys_from_arrow` read rows and keys from any `ArrowColumn`, such as a wrapper over the `FFI_ArrowSchema` and `FFI_ArrowArray` of `arrow::ffi`, and `DenseVectors::to_arrow`, `Matches::keys_to_arrow`, `Matches::distances_to_arrow` and `DenseProducts::to_arrow` write rows, keys, distances and ragged products.
`ArrowExport::into_parts` hands a host export to a consumer that takes the structures by value.
Sequences and shapes cross as a `TapeView`, so the tape converters stay unbound.

### Search

Each configurable verb's config converts into its `Dense*Config` struct, whose other fields are named and default to what the C interface derives.
So the bare value is the whole call, as in `search(&queries, 10, &mut arena)`, `insert(&keys, &vectors)` or `save(path)`, and `..DenseSearchConfig::from(10)` reaches every knob.

```rust
let mut arena = Arena::new_in(&executor, Residency::RAM)?;
let mut stats = DenseTraversalStats::default();
let matches = index.on(&executor).search(&rows(&queries, 768)?, DenseSearchConfig {
    expansion_factor: 128,
    stats: Some(&mut stats),
    ..DenseSearchConfig::from(10)
}, &mut arena)?;
println!("{} distances computed", stats.computed_distances);
```

`query` pairs one query's keys with its distances, nearest first and trimmed to the cells the call wrote, and `iter` walks every query in order.

```rust
for query in matches.iter()? {
    for (key, distance) in query.keys.iter().zip(query.distances) {
        println!("{key} at {distance}");
}
}
```

The breadth of the candidates rides the call rather than the handle, as `expansion_factor` on every config that walks the graph, so a recall sweep is a loop over `ef` values against one immutable index, with no mutation and no synchronization between points.
`traversal: Traversal::Scan` scores every entry instead of walking, on every residency, which gives that sweep its exact ground truth.
`DenseTraversalStats` reports the members visited, the distances computed and the starvation `restarts`, a graph-connectivity signal rather than a cost, overwritten by every call it is passed to.

### Filtered Search

Cross-referencing an external database during traversal beats paging through results and filtering afterwards.
Non-matching entries still route the traversal, so recall does not collapse at low selectivity.

```rust
let mut arena = Arena::new_in(&executor, Residency::RAM)?;
let is_odd = |key: Key| u64::try_from(key).is_ok_and(|value| value % 2 == 1);
let matches = index.on(&executor).search(&rows(&query, 768)?, DenseSearchConfig {
    predicate: Some(Predicate::each(&is_odd)),
    ..DenseSearchConfig::from(10)
}, &mut arena)?;
```

A predicate is `Fn` and `Sync`, since the executor's threads call it together.
`Predicate::each` answers one key at a time, asked as candidates are scored, while `Predicate::batch` answers a slice of keys into a slice of `Admission`s, each starting as `Admission::Reject`, and is asked once per traversal round, for a handler that pays per call, such as a lookup in an external database.
`Predicate::batch(&handler).cheap()` asks it as candidates arrive instead.
A VRAM handle refuses a host predicate with `Status::Unsupported`.

Every long verb's config takes a `progress` handler, called with the units finished so far and the units the call finishes if it runs to the end.
Answering `ControlFlow::Break(())` stops the call at the next increment boundary.

```rust
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

let deadline = Instant::now() + Duration::from_secs(30);
let mut before_the_deadline = move |_finished: usize, _total: usize| match Instant::now() < deadline {
    true => ControlFlow::Continue(()),
    false => ControlFlow::Break(()),
};
let refined = index.on(&executor).refine(DenseRefineConfig {
    expansion_factor: 128,
    progress: Some(Progress::new(&mut before_the_deadline)),
    ..DenseRefineConfig::default()
});
if let Err(failure) = refined {
    assert_eq!(failure.status, Status::Cancelled, "only the deadline stops it");
}
```

The handler is `FnMut` and `Send` where a predicate is `Fn` and `Sync`: it arrives on whichever thread advanced the work and never on two at once, which is what lets it hold a counter or a deadline without a lock of its own.
Reports are denominated in whatever the verb consumes: entries for an insertion, queries for a search, a phase's entries or islands for a refine or a reshard, draws for a sample, shards for a checkpoint, and bytes for a buffer.
How often they arrive is the increment's size rather than a guarantee, so read the counts and never the number of calls.

What a stop leaves behind is each verb's own contract.
An `insert` cannot be stopped: it claims every entry before its first report, ignores a `Break`, and publishes the whole batch at once.
A stopped search reports `Status::Cancelled` and leaves no matches.
A stopped `refine` or `reshard` reports `Status::Cancelled` and leaves a graph that saves; without a plan it closes the round where it stopped, and with one it leaves the plan live for the next call.
A stopped load creates no index, and a stopped `save_buffer` leaves no monolith.

### Retrieval and Streaming

`get` lands every vector stored under a key in an arena, converted to the scalar type you name, one row per entry in insertion order; an absent key yields no rows.

```rust
let mut arena = Arena::new_in(&executor, Residency::RAM)?;
let vectors = index.on(&executor).get::<f32>(key, &mut arena)?;
println!("{:?}", vectors.view()?.shape());
let vectors = index.on(&executor).get::<f32>(key, &mut arena)?;    // rewinds it, so the vectors above are gone
```

A cursor walks the index contents, reading each shard's publication watermark as it enters that shard, so an entry once passed is never revisited.
Without start keys it yields every entry as stored; with them, the starts' own entries first, then the entries those link to breadth-first, each once.
`next_keys` walks the key column alone, and `next_links` copies the keys each entry links to beside it, both into an arena; the vectors themselves come from `get`.
A cursor opens on the index and keeps no executor: `cursor.next_links(..)` pulls on the calling thread, and `cursor.on(&executor).next_links(..)` blocks on the executor named for that pull.

```rust
let mut arena = Arena::new_in(&executor, Residency::RAM)?;
let mut cursor = index.cursor(&[])?;
loop {
    let batch = cursor.on(&executor).next_links(1024, &mut arena)?;
    if batch.written() == 0 { break; }
    println!("{} keys, the first linking to {:?}", batch.keys()?.len(), batch.links(0)?);
}
```

A search stream is a resumable best-first traversal, so callers that post-filter aggressively pull until satisfied instead of guessing "k" upfront.
It walks exactly one query row, and each pull lands up to `wanted` more matches in an arena as the one query of `Matches`, empty once the walk is drained.
No residency implements the stream yet, so the engine answers `Status::Unsupported`.

```rust
let mut arena = Arena::new_in(&executor, Residency::RAM)?;
let mut stream = index.search_stream(rows(&query, 768)?)?;
'pulls: loop {
    let pulled = stream.on(&executor).next(64, &mut arena)?;
    let found = pulled.query(0)?;
    if found.keys.is_empty() { break; }
    for (key, distance) in found.keys.iter().zip(found.distances) {
        if *distance > 0.3 { break 'pulls; }
        println!("{key} at {distance}");
}
}
```

### Sampling

`sample` draws keys around a focus, each hanging from a shown or earlier draw, and places them in three dimensions beside the keys already shown, so a view grows one connected sample as it zooms.

```rust
let drawn = index.on(&executor).sample(
    256,
    &mut arena,
    DenseSampleConfig { shown: &shown, shown_coordinates: &xyz, focus: &near, seed: 42, ..Default::default() },
)?;
let (keys, places) = (drawn.keys()?, drawn.coordinates()?);
```

### Refinement

`refine` re-runs the neighbor selection over entries already in the graph and returns a `RefineReport` of the nodes re-selected, those whose neighbors `changed`, the islands found and reconnected, the neighborhoods re-stitched with the links added and dropped, the `verdict`, and the `opening` and `reachability` health checks around the round, so a batch built at a low expansion factor reaches the quality of a slower build afterwards.
A `verdict` other than `RefineVerdict::Improved` is what settled looks like.
On a RAM handle searches may run throughout, on a VRAM one they may not, and insertions never may.

```rust
let receiver = index.on(&executor);
while receiver.refine(DenseRefineConfig { expansion_factor: 128, ..DenseRefineConfig::default() })?.verdict == RefineVerdict::Improved {}
```

On a loaded NVMe handle `memory_limit` bounds the bytes a round holds for the one part it rewrites: zero rounds the part in RAM, and a smaller budget streams its rounds from the drives.

A `DenseRefinePlan` from `index.refine_plan()` holds a round across calls and never outlives the index or an executor a call ran it on: a stop leaves it live, the next call holding it continues where it stopped, `phase` reports the `Phase` the call stopped in, and `refine_plan_finish` closes it.
A finish refused while another call holds the executor leaves the plan live, and its drop frees it, finished or not.

```rust
let (mut plan, mut phase) = (index.refine_plan(), PhaseProgress::default());
while let Err(failure) = receiver.refine(DenseRefineConfig {
    progress: Some(Progress::new(&mut before_the_deadline)),
    plan: Some(&mut plan),
    phase: Some(&mut phase),
    ..DenseRefineConfig::default()
}) {
    assert_eq!(failure.status, Status::Cancelled);
    println!("stopped in {} at {} of {}", phase.phase, phase.completed, phase.total);
}
let report = receiver.refine_plan_finish(&mut plan)?;
```

A deferred call owns the plan it holds rather than referencing it, and `with_inputs` hands the plan back beside the answer.

```rust
let (answer, config) = index.deferred(&executor).refine(DenseRefineConfig::from(plan))?.with_inputs().wait();
let plan = config.plan.expect("the call hands its plan back");
```

### Resharding

`reshard` moves the entries of its `sources` into its `targets`, keeping their links rather than re-inserting their entries, then runs a round on every target that took entries; the receiver supplies the executor.
Several sources gather into the one target among them, one source cuts into several empty targets, and one handle alone recuts its own shards in place under `shard_capacity`.
Every handle stays yours: a source the targets do not name ends empty and live.
Readers of a RAM target may keep searching throughout, while a VRAM one admits no overlapping search.

```rust
index.on(&executor).reshard(DenseReshardConfig { sources: &[&index, &first_shard, &second_shard], targets: &[&index], ..Default::default() })?;
index.on(&executor).reshard(DenseReshardConfig { sources: &[&index], targets: &[&left, &right], ..Default::default() })?; // two empty targets take a part each
```

A stopped `reshard` cuts only its closing rounds, every entry already moved, and reports `Status::Cancelled`; a `DenseReshardPlan::over(&sources, &targets)` continues it as a refine plan does, moving its own lists and never outliving them, and `reshard_plan_finish` closes it.

### Sparse Multiplication

`multiply` and `maxsim` treat the index as a sparse operand rather than as a kNN store, and each folds its arithmetic into the graph walk instead of materializing a match list.
Both need logits rather than distances, so they run on an inner-product index alone.

`multiply` is a sparse matrix product: every left row is walked against the index, and every pair the walk scored lands in an arena as one ragged run, in traversal order.
`wanted` keeps the first pairs of each row, where zero keeps every pair, and `required` counts how many there were.
The run's Apache Arrow offsets land in the arena beside the keys and products.

```rust
let mut arena = Arena::new_in(&executor, Residency::RAM)?;
let products = index.on(&executor).multiply(&rows(&left, 768)?, 32, &mut arena)?;
for row in products.iter()? {
    println!("{} pairs", row.keys.len());
}
```

### Late Interaction

`maxsim` is late interaction - every query row takes its best match within a key, and those maxima sum to that key's score.
A document is one key holding its token rows, which is what a `values_per_key` above one exists for, and the wanted count is over documents rather than rows.
Each query lands its best documents, largest score first, in the same ragged `DenseProducts` run `multiply` returns, and a `wanted` of zero keeps every document the query scored.

```rust
let documents = index.on(&executor).maxsim(&rows(&tokens, 768)?, tokens_per_query, 10, &mut arena)?;
for query in documents.iter()? {
    println!("best {:?} of {} documents", query.keys.first(), query.keys.len());
}
```

### Introspection

Read an index's size, memory and dispatched classes, the kernels compiled in and runnable here, how much of the graph a search reaches, and how many entries share a key:

```rust
let description = index.describe()?;
println!("{} entries in {} bytes", description.size, description.memory_usage);
println!("dispatched to {:?} and {:?}", description.cpu_class(), description.gpu_class());
println!("compiled for {}", usearch::capabilities_compiled());
println!("available here {}", usearch::capabilities_available());

let reachability = index.health()?;
println!("{} of {} entries reachable", reachability.reachable, reachability.audited);

println!("{} entries under {key}, contained: {}", index.count(key)?, index.contains(key)?);
```

`describe` reads the frozen metadata and the counters once each, so under concurrent insertions they may come from slightly different moments, and `memory_usage` excludes the executor's scratch.
`health` measures how much of the graph a search reaches from the root; entries it misses stay unfound until a `refine` re-links them.
`contains` is the blocking shorthand for a nonzero `count`.

## Sequence Indexes

A `SequenceIndex` searches proteins, DNA, RNA and UTF-8 text, each under the metric made for it.
Its sequences cross as one `TapeView`, the Apache Arrow `Binary` layout of bytes end to end around one more offset than entries: `TapeView::of` packs separate entries, and `TapeView::new` views the two runs of an Arrow column as they are.

```rust
let options = SequenceOptions { metric: SequenceMetric::UTF8Containment, ..SequenceOptions::default() };
let index = SequenceIndex::init_ram(&options, &[])?;
let words = TapeView::of(["The Quick Brown Fox", "jumps over the lazy dog", "a single step"]);
index.insert([Key::from(1u64), Key::from(2u64), Key::from(3u64)], words)?;

let mut arena = Arena::new()?;
let matches = index.search(TapeView::of(["LAZY DOG"]), 1, &mut arena)?;
assert_eq!(matches.query(0)?.keys, [Key::from(2u64)]);
```

| Metric                             | Sequences   | Score                             | Default costs                |
| :--------------------------------- | :---------- | :-------------------------------- | :--------------------------- |
| `SequenceMetric::ProteinAlignment` | proteins    | global alignment with linear gaps | BLOSUM62, gap 7              |
| `SequenceMetric::DNAOverlap`       | DNA and RNA | shifted overlap ¹                 | transitions at half ², gap 2 |
| `SequenceMetric::UTF8Containment`  | UTF-8 text  | missing windows ³                 | none                         |

> ¹ Also as the reverse complement.
> ² A transition costs half a transversion.
> ³ The share of the query's windows the stored side lacks, case-folded.

`SequenceOptions::costs` takes a `SequenceCosts`, 256 × 256 similarities between raw bytes with a gap cost; `None` keeps the metric's own, and a containment refuses any.
`SequenceOptions::sketch_bytes` sets the bytes of the sketch in front of each stored sequence, a multiple of four, where zero takes the metric's default of 512 for protein alignment and UTF-8 containment.
A DNA overlap keeps no sketch and refuses any.
Inputs are raw bytes, which the library folds into classes itself, so there is nothing to pack.
A checkpoint records the classes and costs, so loads and views take none.
Stored sequences read back folded: packed class codes for proteins, class bytes for DNA, and case-folded UTF-8 for text.
`get` writes a key's sequences into an arena as `Tape`, and `count` reports a key's entries with their total and largest byte lengths.
The verbs come from `SequenceVerbs`, and the receivers, reports and plans work as the dense ones do: `refine` and `reshard` take a `SequenceRefinePlan` or a `SequenceReshardPlan` and answer a `RefineReport`.

## Shape Indexes

A `ShapesIndex` searches 3D point clouds of any size, like molecules, conformers and protein backbones, invariant to rotation and translation, and the unordered kinds to reflection and point order too.
Its tape holds `[x, y, z]` points end to end, with offsets that count points, as an Arrow `List` column lays them out:

```rust
let index = ShapesIndex::init_ram(&ShapesOptions::default(), &[])?; // Chamfer over f32 points
let pair: [[f32; 3]; 2] = [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]];
let triple: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]];
index.insert([Key::from(1u64), Key::from(2u64)], TapeView::of([&pair[..], &triple[..]]))?;

let probe: [[f32; 3]; 2] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
let mut arena = Arena::new()?;
let matches = index.search(TapeView::of([&probe[..]]), 1, &mut arena)?;
assert_eq!(matches.query(0)?.keys, [Key::from(1u64)]);
```

The metrics are Chamfer, Hausdorff, Gromov-Wasserstein, Wasserstein-Procrustes and Warping-Procrustes, over `f16` or `f32` storage, whatever scalar the points arrive in.
`ProteinSuperposition` and `RNASuperposition` compare ordered backbones, tell mirror images and reversed chains apart.
A non-zero `points` in `ShapesOptions` freezes every shape's point count.
`get::<Value>` converts each shape to the scalar it is asked for and returns it in its inserted pose, and `count` reports a key's total and largest point counts.

## Geospatial Indexes

A `GeospatialIndex` searches observations on and above the Earth, like photos, video frames, drone footage and sensor fixes.
`GeospatialObservation` is the library's own eleven doubles, so a slice of them crosses with no copy; a field no device recorded stays NaN, which only widens the tests that read it, and `GeospatialObservation::at` leaves every field but the position that way:

```rust
let index = GeospatialIndex::init_ram(&GeospatialOptions::default(), &[])?;
let stops = [
    GeospatialObservation::at(51.5308, -0.1238), // every other field unrecorded, NaN
    GeospatialObservation::at(51.5320, -0.1233),
    GeospatialObservation::at(51.5033, -0.1196),
];
index.insert([Key::from(1u64), Key::from(2u64), Key::from(3u64)], &stops)?;

let mut arena = Arena::new()?;
let nearby = index.within(&stops[..1], 500.0, &mut arena)?;
assert_eq!(nearby.query(0)?.keys.len(), 2); // both stops within 500 metres, in chord metres
```

`within` reports every entry the relation admits inside the radius, however many, while `search` ranks the `wanted` nearest, a zero `metres` ranking by distance alone.
The relation is a field of each call's config: `Near` widens the radius by both positions' accuracies, `Sees` and `Seen` test the view cones, and `Visible` tests a line of sight over the `GeospatialTerrain` the handle was built with.
`get` returns a key's observations within the stored rounding.

## Keys

A `Key` is a 128-bit identity, rendered as a lowercase dashed UUID, so `Key::from(42u64)` prints as `00000000-0000-0000-0000-00000000002a`.
`Key::NIL` is the all-zero key.

```rust
let key = Key::from(42u64);
let wide = Key::from(0x0123_4567_89ab_cdef_0123_4567_89ab_cdefu128);
let parsed: Key = "00000000-0000-0000-0000-00000000002a".parse()?;
assert_eq!(u64::try_from(parsed), Ok(42));                // refused when the high eight bytes are set
assert_eq!(u128::from(wide), 0x0123_4567_89ab_cdef_0123_4567_89ab_cdef);
```

The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#keys).

## Residency

Where the payload lives is the constructor's name, so a residency an index lacks has no constructor to call.
Each takes only the placement its own hardware has, as memory domains, devices or paths, and an empty list derives every placement but the devices, which you always name.

```rust
use std::path::Path;

let in_ram = DenseIndex::init_ram(&options, &[0, 1])?;               // one graph per socket
let in_vram = DenseIndex::init_vram(&options, &[0, 1, 2, 3])?;       // sharded, never replicated
let on_nvme = DenseIndex::view_nvme(DenseViewNVMEConfig {
    paths: &[Path::new("/mnt/nvme0")],                               // striped across the drives named
    key_table_limit: 1 << 30,                                        // keys resolved through RAM by the executor
    ..DenseViewNVMEConfig::from("index.safegraphs")
})?;
```

With a zero `key_table_limit`, an NVMe view holds nothing per entry, so `count`, `get`, `sample`, MaxSim and hinted searches fail with `Status::Unsupported`.
`load_nvme` takes the same config and opens a manifest writable for `refine`.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#residency).

## Serialization

The path extension picks the layout: a `.safegraphs` path is one monolith, and a `.safegraphs.json` path is a manifest cataloging many.

```rust
index.on(&executor).save("index.safegraphs")?;
let loaded = DenseIndex::load_ram("index.safegraphs")?;
let gpu = Executor::for_vram(ExecutorForVRAMConfig { devices: &[0], ..ExecutorForVRAMConfig::default() })?;
let placed = DenseIndex::load_vram(DenseLoadVRAMConfig {
    executor: Some(&gpu),
    ..DenseLoadVRAMConfig::from("index.safegraphs")
}, &[0])?;
let viewed = DenseIndex::view_ram("index.safegraphs")?;          // read-only, served from the mapping
let metadata = DenseIndex::metadata("index.safegraphs")?;        // geometry without loading a shard
let monolith = index.on(&executor).save_buffer(&mut arena)?;     // one monolith, in memory
let restored = DenseIndex::load_ram_buffer(monolith.view()?)?;
```

The metadata holds only the four fields a checkpoint froze, so `values_per_key` and the placement stay yours to set in the load config.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#serialization).

## Receivers & Deferred Calls

The receiver decides where a verb runs and how it completes, while the verb and its arguments stay the same:

- `index.search(..)` runs on the calling thread, through `&DenseIndex`.
- `index.on(&executor).search(..)` blocks on the executor.
- `index.deferred(&executor).search(..)` answers a `Deferred`, which submits the call once first polled or waited on.

`DenseVerbs` writes every verb once for all three.
A blocking verb returns its `Result` directly, so nothing about asynchrony reaches a caller who never asks for it.
An `On` refers to the index and the executor, so neither it nor a `Deferred` it makes can outlive them.
A cursor or a stream takes the same `on(&executor)` per pull and keeps no executor of its own.

```rust
use numkong::Matrix;

let queries = Matrix::<f32>::from_slice(&slab, &[2, 4]).expect("8 values fill 2 × 4");
let call = index.deferred(&executor).search(queries, 10, &mut arena)?; // Deferred<'_, DenseSearch<..>>
let matches = call.wait()?;                                            // or, inside async code: call.await?
```

A deferred call starts when it is first polled or waited on, the way Rust futures do.
The `?` on creation carries the binding's own refusals, such as a key count that disagrees with the rows, and the library's refusals arrive at `.await` or `.wait()`.
A `Deferred` owns the inputs the library reads until the call is final, and refers to the index and the arena, as a blocking call does.
Inside an `async` block, `.await` submits the call and polls its status word until it is final, so other tasks run meanwhile, while `wait` blocks the thread without spinning.
Dropping a submitted `Deferred` waits for its call, and dropping one never polled runs nothing.

Fanning out over shards takes one executor and one arena per call, and a join polls every call in place:

```rust
async fn search_both<'arena>(
    (east, east_executor, east_arena): (&DenseIndex, &Executor, &'arena mut Arena<'_>),
    (west, west_executor, west_arena): (&DenseIndex, &Executor, &'arena mut Arena<'_>),
    queries: Matrix<f32>,
) -> Result<(Matches<'arena>, Matches<'arena>)> {
    let east_call = east.deferred(east_executor).search(queries.clone().expect("room for a copy"), 10, east_arena)?;
    let west_call = west.deferred(west_executor).search(queries, 10, west_arena)?;
    let (east_matches, west_matches) = futures::join!(east_call, west_call); // or tokio::join!, both pin in place
    Ok((east_matches?, west_matches?))
}
```

Synchronous code overlaps a call with its own work through `std::thread::scope`, since the crate starts no threads.
The library reads a deferred call's inputs after the verb returns, so a deferred receiver takes owned inputs: keys in a `Vec` or an array, rows in a NumKong `Matrix` or a `MatrixView` with a static lifetime, a `PathBuf`, `String` or `'static` path, and `'static` configs, handlers and value lookups.
Passing `&[Key]` or `&MatrixView` fails to compile with "a deferred receiver needs owned inputs", and a config or view referencing a local fails as "does not live long enough".
A `Deferred` keeps its outcome, arguments, inputs and output slots inline, pinned where it is first polled or waited on, so a deferred call allocates nothing, and `Box::pin` happens only if you choose it.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#receivers--deferred-calls).

## Executors

An executor owns host threads or device streams, and the traversal scratch each of them walks with.
There is a constructor per residency, each taking only what its own hardware has:

```rust
use std::path::Path;

let threads = Executor::for_ram(ExecutorForRAMConfig { threads: 8, ..ExecutorForRAMConfig::default() })?; // zero takes 7/8 of the cores
let domains = Executor::for_ram(ExecutorForRAMConfig {
    memory_domains: &[0, 1],                                              // threads interleaved across two NUMA nodes
    ..ExecutorForRAMConfig::default()
})?;
let capped = Executor::for_ram(ExecutorForRAMConfig {
    cpu_class_ceiling: Some(CPUClass::IntelHaswell),                      // waiters and atomics no newer than Haswell
    ..ExecutorForRAMConfig::default()
})?;
let rings = Executor::for_nvme(ExecutorForNVMEConfig {
    paths: &[Path::new("/mnt/nvme0")],
    threads: 4,                                                           // one submission ring apiece
    nvme_class: Some(NVMEClass::LinuxUring),                              // io_uring or refused
    ..ExecutorForNVMEConfig::default()
})?;
let streams = Executor::for_vram(ExecutorForVRAMConfig {
    devices: &[0, 1],                                                     // one stream per device, scratch grown as asked
    ..ExecutorForVRAMConfig::default()
})?;
let local = Executor::default();                                          // owns nothing, runs on the calling thread

threads.drain(Mood::Spinning)?;                                           // waits out the holding call, then keeps spinning
```

`for_nvme` takes an `NVMEClass` to submit through, opened exactly or refused, while `None` tries io_uring, then AIO, then blocking reads.
`for_vram` takes positions in the listing `gpu_devices` fills, and `device_from_name("rocm:0")` reads one position from its vendor's name for the device.
`for_vram_adopting` adopts your own CUDA or HIP streams, or Metal command queues on Apple, one per device, and stays `unsafe`, since every stream must be live on its device.
Every stream stays yours: the executor waits for it when it closes, and you destroy it after.
An executor is `Send` but not `Sync`, so two threads that genuinely overlap take one apiece, while index handles stay freely shared.
Dropping an executor drains it, then frees it.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#executors).

## Arenas

Every output whose length only the call knows lands in an `Arena` you pass, and the verb answers a view over it without copying.
`Arena::new_in(&executor, Residency::RAM)` places it in host memory, and `Arena::new()` makes host pages for the calling thread.
Under a GPU executor that memory is page-locked and the call copies its outputs there before it is final, while `Residency::VRAM` leaves them in device memory for the next GPU call.
Every call borrows the arena as `&mut Arena<'_>` and its result borrows it in turn, so the borrow checker refuses a stale view at compile time and keeps a call's inputs out of the arena it rewinds.
An `Arena<'executor>` borrows the executor that made it, so every arena drops before its executor, and `Arena::new()` is an `Arena<'static>`.

```rust
let mut arena = Arena::new_in(&executor, Residency::RAM)?;                           // Arena::new() is host pages for the calling thread
for batch in &batches {
    let matches = index.on(&executor).search(batch, 10, &mut arena)?; // rewinds: the last batch's matches are gone
    total += matches.query(0)?.distances.iter().sum::<f64>();
}

let (mut found, mut fetched) = (Arena::new()?, Arena::new()?);       // two live results, two arenas
for &key in index.search(&query, 10, &mut found)?.query(0)?.keys {
    rerank(key, index.get::<f32>(key, &mut fetched)?.view()?);       // rewinds fetched, never found
}
```

A host accessor on device memory fails with `Status::Device`, while Arrow exports still hand it to device code, and `Arena::residency` says where an arena's outputs live.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#arenas).

## Errors

Every fallible call returns `usearch::Result`, whose `Error` holds a `Status` and a static `message`, so nothing allocates on the failure path.
A failure the binding catches before the call crosses the boundary reports the status the engine would have used.

```rust
match index.on(&executor).search(&rows(&query, 4)?, 10, &mut arena) {
    Ok(matches) => println!("{} queries", matches.queries()),
    Err(Error { status: Status::Contended, .. }) => println!("the arena serves another call"),
    Err(error) => println!("{}: {}", error.status, error.message),
}
```

`Status` leaves success to `Result`, so an `Error` never holds `Status::Deferred`, the status of a call not yet final.
`Status`, `Mood`, `Residency`, `Traversal`, `Phase`, `RefineVerdict`, `DenseMetric` and `DType` print through `Display` and parse through `FromStr` the names the C tables own, such as `"out-of-memory"` or `"angular"`.
A panic inside a predicate, progress handler or value lookup aborts the process, since it cannot unwind through the library, so handlers report through what they capture.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#errors).

## Left Unbound

These C entry points also take a deferred completion, but the crate calls them blocking, whatever receiver you hold:

- The `load_*` family, `view_nvme`, `metadata` and `metadata_buffer`, with each load config's `executor` choosing where it fans out.
- `clear`, which runs on the calling thread under `&mut DenseIndex`.
- Cursor and search-stream pulls, which block on the calling thread or on the executor `on` names for that pull.

`init_ram`, `init_vram` and `view_ram` block in C as well.

## Design

- __A thin layer over the C ABI.__
  Every name follows `c/usearch/`: a C verb `usearch_dense_<verb>` is a `<verb>` here, each module mirrors one header, a verb's argument struct becomes its `Dense*Config`, and every wrapper's documentation names the C symbol it calls.
  Enums mirror C enums, never strings.
- __The receiver chooses, the verb stays.__
  `&DenseIndex` runs a verb on the calling thread, `on(&executor)` blocks on an executor, and `deferred(&executor)` submits it, all with the same arguments.
- __Deferred calls use the language's own idioms.__
  A `Deferred` is the `Future` of its call: its first poll submits it, every poll reads the status word through `usearch_outcome_status`, since the library has no wake-up, and `wait` blocks through `usearch_outcome_wait`.
- __No life of its own.__
  The binding starts no threads and keeps no queues; releasing a `Deferred` rides `Drop`, which waits for a submitted call first.
- __Arenas belong to the caller and are reused, never shared.__
  Every output whose length scales with the call lands in an arena the caller passes; the result borrows it, so the borrow checker retires stale views at compile time.
- __Nothing costs anything until it is used.__
  No call allocates, blocking or deferred, and an arena allocates only when a call writes into it.
- __The caller allocates every buffer; no allocator crosses the interface.__
  No allocation callback crosses into the library: payload belongs to the index, placed by its constructor's residency, and scratch belongs to the executor.
- __A deferred receiver refuses referenced inputs at compile time.__
  The `Accepts` bound admits only owned inputs, so a reference the library would read after the verb returns never compiles.
- __Callbacks cross as their C structs.__
  `Predicate`, `Progress` and `GeospatialTerrainFill` each pass one handler as the callback and state C reads, through a trampoline built per handler type, so no handler is boxed or dynamic.

No path through the binding allocates:

| Path                     | Allocations |
| ------------------------ | ----------- |
| Executor or arena made   | 0           |
| Blocking call            | 0           |
| Deferred submit and wait | 0           |
| Each callback            | 0           |

The `allocations` test holds these rows under a counting global allocator.
