# USearch for JavaScript

This package binds the C ABI in `c/usearch/` through a Node-API addon written in plain C over `<node_api.h>`, with no C++ wrapper in between.
It needs Node.js 22 or newer, ships prebuilt addons for Linux and macOS on x86-64 and Arm64 and for Windows on x86-64, and loads as CommonJS or an ES module, with TypeScript declarations.
It exposes dense, sequence, shape and geospatial indexes, each with the same receivers, plans and cursors.

## Installation

Install from npm, which ships the addon prebuilt for Linux and macOS on x64 and Arm64:

```sh
npm install usearch
```

### Building From Source

The addon links against the C interface as a static archive, so `usearch.node` holds the engine inside it rather than beside it.
It needs a C++23 compiler: GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, Xcode 26 or VS 2026, and CMake 4.3.
`cmake-js` compiles it, and `prebuild` stages it where `node-gyp-build` looks:

```sh
npm run prebuild
npm run build-js
npm test
```

The addon holds the members its CMake configure compiled, the `bf16`, `u1x8`, `i8` and `e4m3` dense types and no shapes, sequence or geospatial members by default, as the prebuilt addons do.
The environment widens a source build, as `USEARCH_SEQUENCE_METRICS="utf8-containment" npm run build-native` does, and the suite skips what a build leaves out.

## Quickstart

Create an index, insert a vector, and search it on an executor, writing the matches into an arena:

```js
const assert = require('node:assert');
const usearch = require('usearch');

const index = usearch.DenseIndex.initRam({ metric: usearch.DenseMetric.Euclidean, connectivity: 16, dimensions: 3 });
index.insert(42n, new Float32Array([0.2, 0.6, 0.4]));

const executor = usearch.Executor.forRam(); // Absent counts derive the worker count from the hardware
const arena = new usearch.Arena(executor); // Memory where the executor computes, reused by every call
const matches = index.on(executor).search(new Float32Array([0.2, 0.6, 0.4]), 10, arena); // One query, up to ten matches
const found = matches.get(0);

assert(index.describe().size === 1);
assert.deepEqual(found.keys, usearch.keyFromInteger(42n));
assert(found.scores[0] === 0);
```

## Receivers & Deferred Calls

The receiver chooses where a verb runs and how it completes, and the verb stays the same.
The index runs it on the calling thread, `index.on(executor)` blocks on an executor, and `index.deferred(executor)` submits it there and answers a `usearch.Deferred`:

```js
const matches = index.search(queries, 10, arena);                 // the calling thread
const held = index.on(executor).search(queries, 10, arena);       // blocking, holding the executor until it returns
const call = index.deferred(executor).search(queries, 10, arena); // Deferred<Matches>
```

`DenseIndexOn` and `DenseIndexDeferredOn` offer the same verbs with the same arguments.
Only the blocking receivers add `contains` and `searchStream`, whose every pull blocks, only the index itself adds `cursor` and `attend`, and a cursor's own `on(executor)` names the executor of each pull.
Constructors address no index yet, so no receiver offers them; the ones the C interface lets fan out take an `executor` in their config.

A `Deferred` keeps everything the library reads or writes alive until its call is final: the outcome, the inputs, the outputs and every handle it names.
It is awaitable, implementing the thenable protocol, so `await` reaches it like any other asynchronous value:

```js
const call = index.deferred(executor).search(queries, 10, arena);
if (call.status === usearch.Status.Deferred) {
  // other work
}
const matches = await call; // or: call.wait()
```

`await` polls the status between turns of the event loop, then every millisecond, so no thread waits, while `wait()` blocks the calling thread.
Both answer the same cached result, or throw the same failure, however often they are asked, and `status` reads the outcome without blocking.
`using call = ...` waits for the call before its block ends, and one dropped unfinished is handed back to the collector until it is final, so nothing it reads is freed under the library.
Refusals this binding catches before the call crosses, like keys that do not match the rows, throw at submission.

One call holds an executor at a time, so a second call finding it held finishes at once with `Status.Contended`, and nothing queues.
A deferred call on a RAM or NVMe executor is handed to its pool, whose first worker runs the sequential steps and forks and joins each parallel step, so polling `status` alone finishes it, and its progress handler and predicate run on the pool's threads.
A call without an executor, or any call in a build without OS threads, runs inline, and a VRAM verb returns with the call final unless its documentation says its stream finishes it.
Calls depending on each other are ordered by waiting on the first before submitting the second.
The arrays a deferred verb is handed must not change until it is final, since the library reads them until then.

## Executors

A call that names no executor runs on the calling thread, single-threaded on RAM and on the handle's device and default stream on VRAM, and spawns nothing behind the caller's back.
An `Executor` owns the workers instead, and one can be shared by several indexes.
Each residency has its own factory:

```js
const hostPool = usearch.Executor.forRam({ threads: 2, memoryDomains: [0, 1] });
const devicePool = usearch.Executor.forVram({ devices: [0, 1], scratchLimit: 1 << 30 });
const diskPool = usearch.Executor.forNvme({ threads: 4, paths: ['/mnt/nvme0', '/mnt/nvme1'] });
```

`forRam` creates an executor of host threads and spreads them over the named NUMA nodes, absent naming none and spreading them over every node.
`forVram` opens one stream on each named ordinal, absent taking every listed device of the first vendor with a known class, created and destroyed with the executor; `streams` given as `BigInt` addresses of CUDA or HIP streams or Metal command queues, one per device, are adopted instead, a stream destroyed with the executor and a queue retained.
It takes no thread count because one host thread drives one stream per device, so the device list is what sizes the work rather than a number of workers.
`forNvme` opens one submission ring per worker over the named device or directory paths, absent deriving them.
Its `nvmeClass`, a name such as `'linux-uring'`, pins the I/O engine every ring submits through, opened exactly or refused, while absent tries io_uring, then AIO, then blocking reads.
Each factory's config holds only what its own C structure takes: `memoryDomains` for RAM, `devices` for VRAM, and `paths` for NVMe.

`drain(mood)` waits until no call holds the executor, then idles the workers in a `usearch.Mood`: `Parked` threads sleep, and `Spinning` ones stay hot for the next call's latency.
The collector frees an executor eventually, and `free()` waits out the call holding it and joins its workers now; a freed executor is refused by every later call.

## Arenas

Every output whose length only the call knows, such as matches, rows, products, monoliths and cursor or stream batches, lands in an `Arena` you pass, and the verb answers a view over it without copying.
`new Arena(executor)` places it where that executor computes, decided once, and `new Arena()` makes host pages for the calling thread.
Each call rewinds its arena, so the previous call's views die and a steady loop allocates once.
To keep a result past the next call, or to read one while making the next, pass that call another arena.
An arena serves one call at a time, so each deferred call needs its own.
A deferred call uses its arena as a blocking one does: another call naming it before the first is final finishes with `Status.Contended`, and `free()` waits for it.
A view ends at the next call on its arena: that call detaches every typed array over the previous call's outputs before it rewinds them, so an old view reads as empty, with `buffer.detached` set, instead of whatever the arena holds next. `free()` detaches the views still held the same way, and a call naming a freed arena is refused with `Status.InvalidArgument`.
An arena from a VRAM executor may hold device memory, which `arena.describe().hostAccess` names: when it is `HostAccess.Refused`, a verb throws `Status.Device` rather than view the outputs.
It grows, fills and frees on that executor's first stream, so it serves only calls on that executor and keeps it alive until freed; free every arena before its executor, while one made without an executor lives until it is freed.

```js
const { Arena, keyAt } = usearch;
using arena = new Arena(executor); // new Arena() is host pages for the calling thread
for (const batch of batches) {
  const matches = index.on(executor).search(batch, 10, arena); // rewinds: last batch's matches are gone
  total += matches.scores.reduce((sum, score) => sum + score, 0);
}

using found = new Arena(), fetched = new Arena(); // two live results, two arenas
const nearest = index.search(query, 10, found).get(0);
for (let position = 0; position < nearest.count; position++)
  rerank(keyAt(nearest.keys, position), index.get(keyAt(nearest.keys, position), fetched));

// One executor and one arena per submitted call
const calls = shards.map((shard, at) => shard.deferred(executors[at]).search(queries, 10, arenas[at]));
const results = [];
for (const call of calls) results.push(await call); // or: call.wait()
```

Only fixed-size reports, like `describe` and the telemetry readings, come back as plain objects.

## Keys

A key is __sixteen opaque bytes__, most significant first, and that is the only form a full 128-bit key survives.
Matches hold them as one `Uint8Array` of sixteen bytes per match, which is byte-for-byte what the engine writes, so a batch of results needs no conversion pass and no object per match.
The canonical rendering is the lowercase dashed UUID the ABI fixes, and that is a rendering rather than a second carrier.

```js
usearch.keyFromInteger(42n);                 // Uint8Array(16), 42 in the trailing byte
usearch.formatKey(usearch.keyFromInteger(42n)); // '00000000-0000-0000-0000-00000000002a'
usearch.parseKey('f81d4fae-7dec-11d0-a765-00a0c91e6bf6'); // Uint8Array(16)
usearch.keyAt(matches.keys, 0);                           // the first key, as a view rather than a copy
usearch.integerFromKey(usearch.keyAt(matches.keys, 0)); // its integer, when it was inserted as one
```

An integer key parks in the trailing eight bytes with the leading eight zeroed, so `42n` prints as `00000000-0000-0000-0000-00000000002a`.
`integerFromKey` throws on a key whose leading bytes hold anything, since no integer spells it.

Keys are accepted in every one of those spellings, plus a `BigUint64Array` of integer keys, which stays the convenient path for services that number their entries:

```js
index.insert(42n, vector);                                     // a BigInt
index.insert(new BigUint64Array([15n, 16n]), vectors);         // a run of integers
index.insert('f81d4fae-7dec-11d0-a765-00a0c91e6bf6', vector);  // a dashed UUID
index.insert(usearch.parseKey('f81d4fae-7dec-11d0-a765-00a0c91e6bf6'), vector); // bytes
```

A single key broadcasts across every row of a batch, and a `Uint8Array` of keys crosses without a copy.

## Errors

Failures throw an `Error` whose `code` is a `usearch.Status`, one member per status of the C interface, spelled as its canonical name such as `'shape-mismatch'`.
Refusals this binding raises before a call crosses hold the same codes, so a caller branches on the fault rather than on which side of the boundary saw it.
The engine checks every row's width against the geometry it froze, so a narrow row surfaces as its `ShapeMismatch`:

```js
try {
  index.insert(43n, new Float32Array([0.2, 0.6]));
} catch (error) {
  assert(error.code === usearch.Status.ShapeMismatch);
}
```

TypeScript callers can narrow a caught value to the exported `USearchError` type, an `Error` with that `code`.

## Residency

An executor and an index are each built through the residency they drive, so a direct `new usearch.Executor()` or `new usearch.DenseIndex()` throws and names the factories instead.
An index runs its verbs only on an executor of its own residency, and `arena.describe()` reports where an arena's outputs live as `{ residency, device, vendor, vendorOrdinal, hostAccess }`, with `device` and `vendorOrdinal` set to null and `vendor` set to `"unknown"` for host pages.

```js
const hostIndex = usearch.DenseIndex.initRam({ dimensions: 128 }, [0, 1]);
const deviceIndex = usearch.DenseIndex.initVram({ dimensions: 128 }, [0, 1]);
const diskIndex = usearch.DenseIndex.viewNvme('index.safegraphs.json', { executor: diskPool, paths: ['/mnt/nvme0', '/mnt/nvme1'] });
```

`initRam` shards over the named NUMA nodes, absent spreading the shards over every node, and `initVram` over the named device ordinals, absent taking device zero.
An NVMe index is never initialized, only served in place from a checkpoint, read-only, and `keyTableLimit` holds a key table of up to that many bytes on the executor's memory domain; without one, `count`, `get`, `sample`, `maxsim` and hinted searches refuse with `Status.Unsupported`.
`loadNvme` takes the same arguments and opens a manifest writable, so `refine` rewrites its parts one at a time, while a lone monolith refuses with `Status.Unsupported`.
An index's `free()` waits for every deferred call naming it, and a freed index refuses every later call.
Call it only after every cursor made from the index is freed and every plan finished, as C requires, or leave the index to the collector, which a live cursor keeps from freeing it first.

## Serialization

Persist and restore an index through the filesystem, or through memory when checkpoints live in an object store.
Loading creates a new index, its geometry read from the checkpoint, so the verb names where it lands:

```js
index.on(executor).save('index.safegraphs');
const loaded = usearch.DenseIndex.loadRam('index.safegraphs', { executor, memoryDomains: [0, 1] });
const onDevice = usearch.DenseIndex.loadVram('index.safegraphs', { executor: devicePool, devices: [0] });
const viewed = usearch.DenseIndex.viewRam('index.safegraphs'); // Read-only, served from a memory mapping

const monolith = index.on(executor).saveBuffer(arena); // A Monolith using the arena
const restored = usearch.DenseIndex.loadRamBuffer(monolith, { executor });
```

`valuesPerKey` bounds a live handle rather than the file, so a load takes it among its config.

Read a checkpoint's geometry before deciding how to open it:

```js
const metadata = usearch.DenseIndex.metadataRead('index.safegraphs', { executor });
const fromMemory = usearch.DenseIndex.metadataReadBuffer(monolith, { executor });
```

## Dense Indexes

A dense index holds equidimensional embeddings.
Only `dimensions` is required, and every other field derives from the geometry when it is left out:

```js
const index = usearch.DenseIndex.initRam(
  {
    dimensions: 128,
    metric: usearch.DenseMetric.Inner, // or Angular, the default, Euclidean, Hamming, Jaccard
    quantization: usearch.Scalar.BF16, // the default, or F16, E5M2, E4M3, E3M2, E2M3, I8, I4x2, U8, U4x2, U1x8
    connectivity: 32, // a power of two; absent derives it from the geometry
    valuesPerKey: 2, // absent is unbounded
  },
  [0, 1], // absent spreads the shards over every NUMA node
);
```

### Rows & Scalars

A bare `TypedArray` is one row, and a `RowsView` is a run of them read in place.
It names the array, the row count, the columns, the bytes between rows, and the scalar kind, so a memory-mapped dataset reaches the index with no reshape and no copy.
`RowsView.of` reads a packed array as rows of the width it is given:

```js
const keys = new BigUint64Array([15n, 16n]);
const vectors = usearch.RowsView.of(new Float32Array([10, 20, 10, 25]), 2); // two rows of two
index.insert(keys, vectors);

const padded = new usearch.RowsView(mapped, rows, 768, 1024 * 4, usearch.Scalar.F32); // a pitch of 1024 floats
const matches = index.search(vectors, 2, arena);
```

The engine converts rows on ingest, so what a caller holds is independent of what the index stores.
A `Float64Array`, `Float32Array`, `Float16Array`, `Int8Array` or `Uint8Array` names its own scalar kind; every other kind travels as bytes in a `RowsView` naming what they mean:

```js
const bits = usearch.DenseIndex.initRam({ metric: usearch.DenseMetric.Hamming, dimensions: 64, quantization: usearch.Scalar.U1x8 });
const packed = usearch.RowsView.of(new Uint8Array([0b10101010, 0, 0, 0, 0, 0, 0, 0]), 64, usearch.Scalar.U1x8);
bits.insert(1n, packed);
bits.search(packed, 2, arena);

const halves = usearch.RowsView.of(new Uint16Array([0x3f80, 0x3f80, 0x3f80, 0x3f80]), 4, usearch.Scalar.BF16);
```

A row run claiming more bytes than its array holds is refused before it crosses.

### Search

`search` lands its matches in the arena as `Matches`, three views: the keys, the scores, and how many matches every query actually found.

```js
const matches = index.search(queries, 10, arena);

matches.queries;   // Queries in the run
matches.columns;   // Columns per query the call wrote, at most its 'k'
matches.counts;    // BigUint64Array, the matches every query found
matches.keys;      // Uint8Array, sixteen bytes per cell, queries laid end to end
matches.scores;    // Float64Array, one distance per cell

const found = matches.get(0); // A QueryMatches pointing into the run rather than a copy
found.count;                  // Matches this query found, never above `wanted`
found.keys;                   // Sixteen bytes per match found
found.scores;                 // One distance per match found
```

Every view reads the arena's own memory rather than a copy, so reading a query costs nothing.
Scores come back as a `Float64Array`, which is the width the ABI writes.

The breadth of the candidates rides every call rather than the construction, so a recall sweep runs against one immutable index with no mutation between points:

```js
index.on(executor).insert(keys, vectors, { expansionFactor: 128 });
index.on(executor).search(queries, 10, arena, { expansionFactor: 64 });
index.on(executor).search(queries, 10, arena, { traversal: usearch.Traversal.Scan }); // exact, on RAM and NVMe handles
```

`insert`, `refine`, `search`, `maxsim`, `multiply` and `attend` each report how much graph they walked, into a `DenseTraversalStats` reading passed through the config:

```js
const stats = new usearch.DenseTraversalStats();
index.on(executor).search(queries, 10, arena, { stats });

stats.visitedMembers;     // entries whose neighborhoods the walk expanded
stats.computedDistances;  // distance evaluations the walk paid for
stats.restarts;           // times the walk fell back to a fresh entry point

const total = new usearch.DenseTraversalStats();  // sweeping, and reading the whole sweep's cost
for (const expansionFactor of [16, 32, 64, 128]) {
  index.on(executor).search(queries, 10, arena, { expansionFactor, stats });
  total.accumulate(stats);
}
```

Telemetry travels through the reading rather than the return value, so `refine` still answers with its report and a ranked verb with its matches, and passing none costs nothing.
A reading is a pure output that each call fully overwrites, so one `DenseTraversalStats` handed to several calls holds the last of them, and a deferred call writes it once it settles.
Use `accumulate` to fold readings together: `expansionFactor` buys recall in distance computations, and only the counters say how many, so a sweep reusing one arena allocates once and reads its cost between the points.

### Filtered Search

A search stream pulls the next-nearest matches on the caller's own thread, which is how a JavaScript predicate filters without reserving a run wide enough to survive it:

```js
using stream = index.on(executor).searchStream(query);
const admitted = [];
for (let pulled = stream.next(16, arena); pulled.counts[0] && admitted.length < 10; pulled = stream.next(16, arena)) {
  const { keys, count } = pulled.get(0);
  for (let position = 0; position < count; position++) {
    const key = usearch.keyAt(keys, position).slice(); // A copy outlives the next pull, a view does not
    if (isVisibleToTenant(key)) admitted.push(key);
}
}
```

The engine-side predicate and the progress handlers are not exposed, for the reason under [Left Unbound](#left-unbound).

### Retrieval and Streaming

`get` exports the vectors stored under one key into the arena, as `f32` unless `scalar` names another kind:

```js
const stored = index.get(42n, arena); // The vectors under a key, as f32 DenseVectors
using bitsArena = new usearch.Arena();
const packed = index.get(42n, bitsArena, { scalar: usearch.Scalar.U1x8 }); // Or as packed bits, in another arena
```

`get` shapes its rows from the width and stride the call reports: `stored.data` holds `stored.rows` rows of `stored.columns` values, `stored.stride` bytes apart, and no rows when the key is absent.

A cursor walks the index instead; each shard's watermark is read as the walk enters it, so an entry once passed is never revisited.
Without start keys it yields every entry in storage order; with them, the starts' own entries first, then the entries those link to breadth-first, each once.
It lands each batch of up to `wanted` keys in the arena, and beside them the keys each links to when `links` asks; the vectors themselves come from `get`:

```js
using cursor = index.cursor();
const pull = () => cursor.on(executor).next(1024, arena, { links: true }); // each pull names its executor
for (let batch = pull(); batch.entries; batch = pull()) {
  writeOut(batch.keys, batch.links.get(0), batch.entries);
}
```

Cursors and streams keep their walk state rather than a thread, and each keeps its index alive until freed.
A cursor keeps no executor: a pull on it runs on the calling thread, and one through `cursor.on(executor)` blocks on that executor.
An index's `close()` releases its memory and files at once and makes every later call on it and on its cursors fail with `Status.Uninitialized`, while the collector frees the small handle left.
A stream pull is an ordinary call on the executor of the receiver that opened it.
No residency implements the stream yet, so the engine answers `Status.Unsupported`, and a stream reports no telemetry, since the ABI gives a resumable walk none.

### Refinement

A cheap insertion pass followed by one refinement reaches a better graph, in less total time, than a single expensive insertion pass:

```js
const pool = index.on(executor);
pool.insert(keys, vectors, { expansionFactor: 32 });
while (pool.refine({ expansionFactor: 128 }).verdict === "improved") {}
```

Each call answers a `DenseRefineReport`: the entries re-selected and changed, the islands found and reconnected, the neighborhoods re-stitched with the links added and dropped, the `verdict` as the library spells it, and the `opening` and closing `reachability` audits.
A caller loops until the `verdict` is no longer "improved".

A `DenseRefinePlan` keeps one root across rounds: each `refine` naming it runs the next round, its `phase` names where the last call stopped, and a receiver's `refinePlanFinish(plan)` closes it with the whole plan's report, as `reshardPlanFinish(plan)` closes a `DenseReshardPlan`.
The index admits no insertion and no save while a plan lives, and nothing finishes a plan for you: one dropped unfinished leaks and keeps its indexes closed.

```js
const plan = new usearch.DenseRefinePlan();
while (pool.refine({ plan }).verdict === "improved") {}
const total = pool.refinePlanFinish(plan);
```

Refinement is a build step rather than a repair.
It adds and removes nothing, and searches may run throughout.

### Resharding

`reshard(sources, targets)` moves the entries of every source into the targets on the receiver's executor, keeping their links rather than re-inserting their vectors, then runs a round on every target that took entries, and answers that round's report, as `refine` does.
Several sources into one target, itself among them, gather into it; one source into several empty targets of the same configuration cuts it into graph-local parts, one per target; one index as its only source and target recuts its own shards into as few as fit `shardCapacity`.
Every index stays yours: a source the targets do not name ends empty and live.
Every handle is checked before the first entry moves, so a refusal, like a source of another scalar refused with `Status.ConfigMismatch`, moves nothing.

```js
index.on(executor).reshard([index, shard], [index]);
index.on(executor).reshard([index], [left, right], { seed: 42 });
index.on(executor).reshard([index], [index], { memoryDomains: [], shardCapacity: 10_000_000 });
```

A `DenseReshardPlan` continues one reshard across calls as a `DenseRefinePlan` continues a refine.
On a loaded NVMe index, `memoryLimit` beside `expansionFactor` bounds the bytes each rewritten part holds in RAM, for `refine` and `reshard` alike; a smaller one streams that part's rounds from the drives.

### Sampling

`sample` draws keys around `focus`, or across the whole index, each hanging from a shown or earlier draw and placed in three dimensions beside the `shown` keys already on screen, so a view grows one connected sample as it zooms.
Equal seeds, shown keys and focus draw equally, and a larger `wanted` draws a superset.
The shown keys, their coordinates and the focus are read in place, so a deferred sample holds those arrays until it is final.

```js
const drawn = index.on(executor).sample(256, arena, { shown, shownCoordinates: places, focus: near, seed: 42 });
drawn.keys; // sixteen bytes per draw
drawn.entryOrdinals; // which of its key's entries each draw is
drawn.parents.get(0); // the shown or earlier draw it hangs from, empty for a root
drawn.coordinates.data; // three f32 values per draw
```

### Sparse Multiplication

`multiply` is the sparse sibling of `search`: every left row emits one pair per column the walk scored rather than one ranked match, so the scores are unnormalized logits and the index must hold the `Inner` kind.
How many pairs a walk scores is known only once it ends, so the call answers with a `DenseProducts` run using its arena, laid out with Apache Arrow offsets:

```js
const index = usearch.DenseIndex.initRam({ metric: usearch.DenseMetric.Inner, dimensions: 128 });
const products = index.on(executor).multiply(left, arena, { wanted: 64 }); // Up to 64 pairs per left row
for (let row = 0; row < products.queries; row++) {
  const pairs = products.get(row); // A QueryMatches over `offsets[row]` up to `offsets[row + 1]`
  for (let pair = 0; pair < pairs.count; pair++) accumulate(row, usearch.keyAt(pairs.keys, pair), pairs.scores[pair]);
}
products.required; // Pairs scored across every left row, before `wanted` cut any
```

Pairs arrive in traversal order rather than sorted, and a `wanted` bound keeps the first ones each walk scored; leaving it out keeps every pair.
The Arrow `offsets`, one longer than the left rows, land in the arena beside the pairs.

### Late Interaction

An index whose `valuesPerKey` is above one holds several token rows per document, and `maxsim` scores documents rather than rows.
It answers the `DenseProducts` run `multiply` does, one run of documents per query, largest first, and a zero `wanted` keeps every document a query scored:

```js
const index = usearch.DenseIndex.initRam({ metric: usearch.DenseMetric.Inner, dimensions: 128, valuesPerKey: 64 });
index.on(executor).insert(documentKeys, tokenRows);

// 32 padded token rows per query, up to 10 documents each, query `i` spanning `offsets[i]` up to `offsets[i + 1]`
const documents = index.on(executor).maxsim(queryTokens, 32, 10, arena);
const best = documents.get(0); // A QueryMatches over the first query's documents
```

### Attention

`attend` is softmax attention over every key a query's graph walk scores, folded as Flash Attention folds key tiles, with no top-k cut: the long tail the walk scores is what brings it toward exact dense attention.
It lands one key-wide row per query in the arena, in the queries' own kind unless `scalar` names another.
The index stores no values: every key a walk scores, 16 bytes apiece, resolves through `rowOf` to a row of `values`, read only during the call rather than copied, as wide as the keys and stored in the index's own scalar kind.
Answering with no row of `values`, or passing values of another width or kind, refuses the call with `ShapeMismatch`, since a missing row is a wrong softmax rather than a smaller one.

```js
// One value row per indexed key, stored like the keys
const values = usearch.RowsView.of(valueMatrix, dimensions);
// The row of `values` a 16-byte key resolves to
const rowOf = (key) => tokenRows.get(usearch.integerFromKey(key));
// A largest logit and a partition per query row, which the caller owns and the call updates in place
const carry = new Float32Array(queries.rows * 2);
// Row `t * 8 + h` is head `h` of token `t`
const outputs = index.attend(queries, values, rowOf, arena, { headCount: 8, carry, scoreScale });
// One key-wide row per query, `outputs.stride` bytes apart
outputs.data;
```

One index holds one layer's one key-value head, so the `headCount` query heads of grouped-query attention share its keys and one walk per token.
An exception `rowOf` throws never unwinds through the library: it reaches the process's `uncaughtException` handlers, and its key resolves to no row, which refuses the call with `Status.ShapeMismatch`.
`rowOf` runs on the host, so `attend` serves RAM handles alone: a VRAM walk resolves rows through a device function, which this binding does not build, and a VRAM arena refuses with `Status.Device`.
The carry is what folds one branch into another over the same queries, by the usual partial-softmax rescaling: attention sinks, a dense recent window, or a second index of one context.
Its two floats travel in one row because a maximum without its partition is a number nothing can rescale, and omitting it altogether starts the softmax fresh.
`scoreScale` multiplies every logit and derives from the geometry when left out, and a wider `expansionFactor` walks further, folding more of the tail.

### Introspection

Describe an index's geometry, size and dispatched classes, test and count a key, audit how much of the graph a search reaches, and read the library's version and kernels:

```js
const { metadata, size, capacity, memoryUsage, cpuClass, gpuClass, shardsCount } = index.describe();
metadata.dimensions;                                   // The frozen geometry, as a checkpoint reports it
const containsKey = index.contains(42n);               // Whether a key is in the index
const count = index.count(42n);                        // The number of vectors under a key
const { audited, reachable } = index.health();        // How much of the graph a search reaches

usearch.version();
usearch.capabilitiesCompiled();
usearch.capabilitiesAvailable();
```

`health` audits from the search landmarks, and entries it misses stay unfound until a `refine` re-links them; its `depthFromRoot` counts the depths the check took to converge.

## Sequence Indexes

`SequenceIndex` searches proteins, DNA, RNA and UTF-8 text, each under the metric made for it.
Its verbs and receivers are the dense ones, and its sequences cross as one Apache Arrow `Tape`, bytes end to end around their offsets: text and `Uint8Array` lists are packed by `Tape.ofSequences`, and a packed `Tape` is read in place.

```js
const { Arena, SequenceIndex, SequenceMetric, integerFromKey } = require("usearch");

const words = SequenceIndex.initRam({ metric: SequenceMetric.Utf8Containment });
words.insert([1n, 2n, 3n], ["Kitten", "Sitting", "Mitten"]);
const matches = words.search(["SITTING"], 1, new Arena());
console.log(integerFromKey(matches.get(0).keys), matches.get(0).scores[0]); // 2n 0
console.log(new TextDecoder().decode(words.get(2n, new Arena()).get(0))); // "sitting"
```

| Metric                            | Sequences   | Score                             | Default costs               |
| :-------------------------------- | :---------- | :-------------------------------- | :-------------------------- |
| `SequenceMetric.ProteinAlignment` | proteins    | global alignment with linear gaps | BLOSUM62, gap 7             |
| `SequenceMetric.DnaOverlap`       | DNA and RNA | shifted overlap¹                  | transitions at half², gap 2 |
| `SequenceMetric.Utf8Containment`  | UTF-8 text  | missing windows³                  | none                        |

> ¹ Also as the reverse complement.
> ² A transition costs half a transversion.
> ³ The share of the query's windows the stored side lacks, case-folded.

`costs` is `{ similarities, gap }`: an `Int8Array` of 256 × 256 scores between raw bytes, viewed for the call, beside a `gap` cost, which the library folds into classes of bytes sharing their rows and columns.
Absent, the index scores by the metric's own costs, and a containment refuses any.
`sketchBytes` sets the bytes of the sketch in front of each stored sequence, a multiple of four, where absent takes the metric's default of 512 for protein alignment and UTF-8 containment.
A DNA overlap keeps no sketch and refuses any.
A checkpoint records the classes and costs, so `loadRam`, `loadVram`, their `Buffer` forms and the views take none, and `describe().metadata` answers the `classes` its costs folded bytes into.
Stored sequences read back folded: packed class codes for proteins, class bytes for DNA, and case-folded UTF-8 for text.
`count` answers `{entries, totalBytes, largestBytes}`, and `get` answers a `Tape` viewed inside its arena.

## Shape Indexes

`ShapesIndex` searches 3D point clouds of any size, like molecules, conformers and protein backbones, with Chamfer, Hausdorff, Gromov-Wasserstein and Wasserstein-Procrustes, all invariant to rotation, reflection, translation and point order, or with Warping-Procrustes, which keeps the order and the handedness of curves and poses.
`ProteinSuperposition` and `RnaSuperposition` compare ordered backbones, tell mirror images and reversed chains apart.
A shape is one `Float32Array`, `Float64Array` or `Float16Array` of `x, y, z` interleaved, and `Tape.ofShapes` packs a list into one tape whose offsets count points.

```js
const { Arena, ShapesIndex, ShapesMetric, integerFromKey } = require("usearch");

const random = () => Math.random();
const shapes = [5, 9, 13].map((points) => Float32Array.from({ length: 3 * points }, random));
const conformers = ShapesIndex.initRam({ metric: ShapesMetric.Hausdorff });
conformers.insert([1n, 2n, 3n], shapes);
console.log(conformers.describe().totalPoints); // 27
const matches = conformers.search([shapes[2]], 1, new Arena());
console.log(integerFromKey(matches.get(0).keys)); // 3n
```

A non-zero `points` option freezes the count every shape holds, and `quantization` picks `f16` or `f32` storage.
`get` converts the points to its `scalar`, `f32` by default, and returns each shape in the pose it was inserted in; `count` answers `{entries, totalPoints, largestPoints}`.

## Geospatial Indexes

`GeospatialIndex` searches observations on and above the Earth, like photos, video frames and sensor fixes, under nearness and view cones.
An observation is eleven doubles in natural units, NaN wherever nothing was recorded, and `observationsOf` packs objects naming the fields into the `Float64Array` every verb reads.

```js
const { Arena, GeospatialIndex, GeospatialRelation, observationsOf } = require("usearch");

const stops = observationsOf([
  { latitudeDegrees: 48.8566, longitudeDegrees: 2.3522 },
  { latitudeDegrees: 48.8656, longitudeDegrees: 2.3522 },
  { latitudeDegrees: 52.52, longitudeDegrees: 13.405 },
]);
const places = GeospatialIndex.initRam();
places.insert([1n, 2n, 3n], stops);
const nearby = places.within(stops.subarray(0, 11), GeospatialRelation.Near, 2000, new Arena());
console.log(nearby.get(0).count); // 2: the two Paris stops, a kilometre apart
```

`search` ranks the `wanted` nearest entries a relation admits, in chord metres, and `within` reports every entry inside the radius as one ragged run per query; a config's `seconds` widen each query's time interval.
`GeospatialRelation` holds the C enumerator values, since the library names no spelling for them.
No handle here holds a terrain, so `Visible` is refused, and `get` returns observations within the stored rounding.

## Left Unbound

A JavaScript callback runs only on the thread owning the JavaScript context, and an executor's threads never are.
A thread-safe function would queue onto a loop that sits blocked inside the verb, so the callback could never run.
That is why `attend` runs on the calling thread alone, where its `rowOf` can, and no executor receiver offers it.
It is also why a search `predicate`, a per-candidate callback the engine calls from the threads it fanned out over, is not exposed at all; pull through `searchStream` instead and filter in JavaScript.
The same reasoning excludes the progress handlers every long verb takes, and the terrain callback a geospatial index fills its heights through.
The Arrow converters of `c/usearch/arrow.h` are not bound either; `Tape` reads the offsets and elements of an Arrow column in place, but no column converts to or from a call's input or output.

## Design

- __A thin layer over the C ABI.__
  Every name follows `c/usearch/`: a C verb `usearch_dense_<verb>` is a camel-cased `<verb>` here, every type is its C name without `usearch_` and `_t`, and a verb's argument structure becomes its `Dense*Config`.
  Enums mirror C enums through the C name tables, so a misspelling is refused rather than read as a default.
- __The receiver chooses, the verb stays.__
  The index runs a verb on the calling thread, `on(executor)` blocks on an executor, and `deferred(executor)` submits it, all with the same arguments.
  Each verb has one body that fills the C structure, and every receiver calls it with its own completion, so no receiver derives from another.
- __Deferred calls use the language's own idioms.__
  `status` polls through `usearch_outcome_status`, `wait()` blocks through `usearch_outcome_wait`, and `await` polls `status` on the event loop, `setImmediate` first and a 1 ms timer after, since the library has no wake-up to register and a parked libuv worker would starve file I/O.
- __No life of its own.__
  The binding starts no threads and keeps no queues; releasing a `Deferred` rides `using` and `Symbol.dispose`, which waits for the call first.
- __Arenas belong to the caller and are reused, never shared.__
  Every output whose length scales with the call lands in an arena the caller passes, and its views are detached at the arena's next call or `free()`.
- __Nothing costs anything until it is used.__
  Submitting a call allocates nothing, and an arena allocates only when a call writes into it.
- __Every wrapper names its C symbol.__
  Each wrapper's documentation names the C function it calls, or says it is binding-only, as `contains`, `keyAt` and `RowsView.of` are.
