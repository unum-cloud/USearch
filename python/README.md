# USearch for Python

The bindings are pure CPython, with no PyBind11, no NanoBind, and no SWIG.
They need CPython 3.12 or newer on Linux, macOS or Windows, and the extension itself never requires NumPy.
Every verb is a batch, and one vector is a one-row matrix, so a memory-mapped dataset reaches the index with no reshape and no copy.
Every modality forwards to the C library, and a residency or verb a build cannot serve raises the status the library answers.

- `usearch.DenseIndex` searches equidimensional dense embeddings.
- `usearch.SequenceIndex` searches variable-length sequences, a batch being a list of `str` or bytes-like objects.
- `usearch.ShapesIndex` searches 3D point clouds of any size, a batch being a list of `(points, 3)` matrices.
- `usearch.GeospatialIndex` searches observations in space and time, a batch being an `(N, 11)` float64 matrix.

Every modality takes the same receivers, `refine` and `reshard`, each with its own pair of plan types, such as `usearch.ShapesRefinePlan` and `usearch.ShapesReshardPlan`.

## Installation

Install from PyPI, which ships wheels for Linux, macOS and Windows on x86 and Arm:

```sh
pip install usearch
```

The wheels hold the default selection: the `bf16`, `u1x8`, `i8` and `e4m3` dense types, and no shapes, sequence or geospatial members.
A build from source needs a C++23 compiler: GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, Xcode 26 or VS 2026, and CMake 4.3.
It widens the selection through the environment:

```sh
USEARCH_SHAPES_METRICS="chamfer;hausdorff" pip install usearch --no-binary usearch
```

## Quickstart

Index ten thousand random 256-dimensional vectors on the calling thread, then search for the ten nearest to each of the first hundred on a thread pool:

```python
import numpy as np
import usearch
from usearch import DenseIndex, DenseMetric, Scalar

index = DenseIndex.init_ram(
    dimensions=256,  # Scalars per vector
    metric=DenseMetric.ANGULAR,  # INNER, ANGULAR, EUCLIDEAN, HAMMING or JACCARD
    quantization=Scalar.BF16,  # The stored scalar type: BF16...E2M3, I8, U8, U1X8
    connectivity=16,  # Connections per node; 0 derives it from the geometry
)

vectors = np.random.randn(10_000, 256).astype(np.float32)
index.reserve(len(vectors))  # Optional capacity hint; inserts grow on demand
index.insert(np.arange(len(vectors)), vectors)  # On the calling thread

pool = usearch.Executor.for_ram()  # The workers a receiver names
matches = index.on(pool).search(vectors[:100], 10)  # Blocking, on the pool, into memory the result owns
assert len(index) == 10_000
assert np.asarray(matches.distances).shape == (100, 10)
key, distance = matches[0][0]
assert distance < 0.001
```

## Receivers & Deferred Calls

The index runs a verb on the calling thread, `index.on(executor)` answers a `usearch.On` whose verbs block on that executor, and `index.deferred(executor)` a `usearch.DeferredOn` whose verbs submit there and answer a `usearch.Deferred`.
The receiver's type alone chooses the completion, so all three offer the same verbs with the same arguments, and no verb takes an `executor=` keyword.

```python
async def nearest(pool):
    call = index.deferred(pool).search(queries, 10)  # a usearch.Deferred, submitted now
    call.status  # usearch.Status.DEFERRED until final
    return await call  # or, outside a coroutine: call.wait()
```

`await` polls the status and, while the call is deferred, re-polls on the next turn of the running loop through `loop.call_soon`, so the coroutine suspends, nothing sleeps and no thread blocks.
Two calls on two executors run together, and `asyncio.gather` awaits both:

```python
async def fan_out(left, left_pool, right, right_pool):
    near_left = left.deferred(left_pool).search(queries, 10)
    near_right = right.deferred(right_pool).search(queries, 10)
    return await asyncio.gather(near_left, near_right)  # both submitted before either is awaited
```

A `Deferred` holds its outcome, its arena and every input buffer the library reads until it is waited on or dropped, and dropping an unfinished one waits for its call.
The full rules live in the [C README](../c/README.md#receivers--deferred-calls).

## Executors

An executor owns host threads or device streams, and an index owns entries, so one pool serves several indexes and the cost of spawning shows at the line that spawns.
Its residency must match that of every index it drives:

```python
pool = usearch.Executor.for_ram(threads=8, memory_domains=[0, 1])  # 0 threads derives from the hardware
device_pool = usearch.Executor.for_vram(devices=[0, 1])  # One host thread, one stream per device
disk_pool = usearch.Executor.for_nvme(threads=8, paths=["/mnt/nvme0", "/mnt/nvme1"])
pool.drain(usearch.Mood.SPINNING)  # Waits, then keeps idle workers hot
```

`memory_domains` are the NUMA nodes the threads stay local to, and `for_nvme` opens one submission ring per worker.
One call holds an executor at a time and nothing queues, so a second call raises `ContendedError`.
A deferred call on a pool of several threads runs on its thread 0, so polling `status` alone finishes it, and its callbacks run on the pool's threads under the GIL.
`close()` or the end of a `with` block closes an executor: receivers naming it refuse calls afterwards with `UninitializedError`, while its threads or streams are freed only once the last arena, result and receiver holding it is gone, so results stay readable.

### Concurrency

The index and its receivers never change after they are made, so threads share them freely, and the extension declares `Py_MOD_GIL_NOT_USED` for free-threaded builds.
Searches never write to the graph, so any number may overlap with insertions, while saving needs a mutation-free window.
An exception escaping a `progress`, `predicate` or `row_of` callback goes to `sys.unraisablehook`, and the callback answers cancel, or rejects its key.

## Arenas

Every output whose length only the call knows lands in a `usearch.Arena`, and the verb answers a view over it without copying.
A call given no arena makes a fresh one on its executor that only its result holds, so that result lives as long as you keep it.
Passing an arena opts into reuse: `usearch.Arena(executor)` places it where that executor computes, `usearch.Arena()` makes host pages for the calling thread, and each call naming it rewinds it, so a steady loop allocates once.
A result must be copied, with `np.array(...)`, or dropped before the next call on its arena:
a result of an earlier call raises `ValueError` once read, and while a view of one is exported - a `memoryview` or NumPy array, a DLPack tensor, an Arrow array, or a read `__cuda_array_interface__` - the next call raises `ContendedError`, which is also a `BufferError`.
An arena serves one call at a time, so each deferred call needs its own, and it holds its executor, whose threads live as long as the arena does.
A VRAM arena holds device memory and serves only its executor's calls, its views exporting `__cuda_array_interface__`, while every view exports `__dlpack__`, so `torch.from_dlpack(vectors)` takes it in place.
`arena.describe()` names the residency, the device, its vendor and vendor ordinal, and `host_access`: where it reads `HostAccess.REFUSED`, the buffer protocol raises `BufferError` and the accessors that read on the host, such as `matches[0]`, raise `DeviceError`.
Sequence and shape search stage their matches on the host and accept `Arena()` even on a GPU executor, keeping host consumers from paying for a final upload.
Dense GPU search writes to the device and takes `Arena(executor)` on its GPU executor.

```python
fetched = usearch.Arena()  # One arena, rewound by every `get`
for key, _ in index.search(query, 10)[0]:  # The matches own their memory
    rerank(np.array(index.get(key, fetched)))  # A copy, so the next `get` may rewind
```

`search` answers a `usearch.Matches`, `get` and `attend` a `usearch.DenseVectors`, a cursor's batches a `usearch.DenseBatch`, `multiply` and `maxsim` a `usearch.DenseProducts`, and `save_buffer` a `usearch.Monolith`.

## Keys

Keys are 128 bits wide and render as lowercase dashed UUIDs.
Integer keys sit in the low eight bytes, so `Key(42)` prints as `00000000-0000-0000-0000-00000000002a`, and several entries may share one key, as `count` reports.

```python
import uuid
from usearch import Key

Key(42)  # from an integer
Key("00000000-0000-0000-0000-00000000002a")  # from the dashed rendering
Key(uuid.uuid4())  # from a `uuid.UUID`
```

A key equals and hashes as the integer or `uuid.UUID` it reads as, and pickles as its sixteen bytes.
No NumPy dtype holds a 128-bit integer, so batch keys travel as big-endian sixteen-byte rows, an `(N, 16)` buffer of `uint8`, and `usearch.keys` holds `integers_to_keys` and `keys_to_integers` for keys that are entry numbers.

## Errors

Every failure raises a subclass of `usearch.Error`, a `RuntimeError` built as `Error(status, message)`, reading the `usearch.Status` member as `status` and the detail as `message`, and printing as `"SHAPE_MISMATCH: detail"`:

```python
try:
    index.on(pool).search(queries, 10, progress=lambda completed, total: completed < 100)
except usearch.CancelledError:
    ...  # The handler stopped the call, which published nothing
except usearch.Error as error:
    print(error.status)  # Status.SHAPE_MISMATCH, Status.READ_ONLY, Status.DEVICE, ...
```

`SUCCESS` and `DEFERRED` raise nothing, and every other member has its own class, which also derives the built-in naming the same fault where one exists:

- `OUT_OF_MEMORY` → `OutOfMemoryError`, a `MemoryError`
- `SHAPE_MISMATCH` → `ShapeMismatchError`, a `ValueError`
- `UNSUPPORTED_LAYOUT` → `UnsupportedLayoutError`, a `ValueError`
- `UNKNOWN_KIND` → `UnknownKindError`, a `ValueError`
- `READ_ONLY` → `ReadOnlyError`
- `IO` → `InputOutputError`, an `OSError`
- `DEVICE` → `DeviceError`
- `MALFORMED` → `MalformedError`, a `ValueError`
- `INTERNAL` → `InternalError`
- `OVERFLOW` → `CapacityOverflowError`, an `OverflowError`
- `UNINITIALIZED` → `UninitializedError`
- `CONFIG_MISMATCH` → `ConfigMismatchError`, a `ValueError`
- `CONTENDED` → `ContendedError`
- `CANCELLED` → `CancelledError`
- `UNSUPPORTED` → `UnsupportedError`, a `NotImplementedError`
- `INVALID_ARGUMENT` → `InvalidArgumentError`, a `ValueError`

Arguments the binding refuses raise at the call, while the engine's refusals of a deferred call raise at `await` or `wait()`, as many times as they are asked.
Enum options take their members, and the binding converts any `int` without checking it, so a value no member holds raises the engine's `InvalidArgumentError`.

## Residency

Where the payload lives is the constructor you call rather than a keyword you pass, one per C lifecycle verb and residency:

```python
DenseIndex.init_ram(256, memory_domains=[0, 1])  # Empty, one shard per NUMA node
DenseIndex.init_vram(256, devices=[0, 1])  # Empty, one shard per device
DenseIndex.load_vram("index.safegraphs", devices=[0, 1])  # Uploaded from a checkpoint
DenseIndex.view_nvme("index.safegraphs.json", paths=["/mnt/nvme0"])  # Served in place from disk
```

`dimensions`, `metric` and `quantization` stay positional, and the rest is keyword-only, including the one residency arm a constructor accepts; another's, such as `devices` to `init_ram`, raises a `TypeError`.
Shards are never replicated, so eight devices host eight slices of one graph, and an index outgrowing them fails rather than paging to the host.
An NVMe path is a filesystem path for a kernel engine, a transport identifier for a userspace one, or a FUSE mount over object storage.
An NVMe view refuses every mutating verb, and `key_table_limit` budgets the bytes of its key table, held in RAM on its executor's memory domain; without one, `count`, `get`, `sample`, `maxsim` and hinted searches raise `UnsupportedError`.
`load_nvme` opens a manifest writable instead, so `refine` rewrites its parts one at a time, while a lone monolith raises `UnsupportedError`.
`close()`, or the end of a `with` block, waits out the calls in flight, then releases the index's memory and files at once.
Later calls on it, and on cursors, plans and streams made from it, raise `UninitializedError`.
Closing twice does nothing.

## Serialization

Save an index to one `.safegraphs` file, then load it back as a new mutable index, or serve it in place without copying:

```python
index.on(pool).save("index.safegraphs")
copy = DenseIndex.load_ram("index.safegraphs", executor=pool)  # A new, mutable index in host memory
view = DenseIndex.view_ram("index.safegraphs")  # Served in place, read-only
```

Loading creates a handle, its geometry read from the checkpoint's headers, fanning out over its `executor=` or reading on the calling thread, and a cancelled or failed load creates none.
A view maps the file, so opening costs the headers alone, and every mutating verb on it raises `ReadOnlyError`.
`metadata_read` answers a `DenseMetadata` whose fields are the geometry every empty constructor takes, never the residency, which stays the caller's choice.
`save_buffer` writes one monolith of every shard into its arena, and `load_ram_buffer` and `metadata_read_buffer` read one back from any buffer.

## Dense Indexes

### Rows & Scalars

Inputs arrive through DLPack first, then PEP 3118 and `__array_interface__`, so a PyTorch, JAX or CuPy tensor needs no round-trip through NumPy, on the host or on its GPU.
Only the row stride may vary, and a `dtype=` names the scalar type a buffer cannot spell, such as `Scalar.BF16` over raw bytes.
In `get` and `attend`, an `outputs_dtype=` names the scalar type the verb exports as, converted from storage.

### Search

A ranked verb answers a `Matches` that reads through to three outputs in the arena, each row bounded by its count:

```python
stats = usearch.DenseTraversalStats()  # Overwritten by every call, summed with `+=`
matches = index.on(pool).search(queries, 10, expansion_factor=64, stats=stats)
matches.keys  # shape (queries, columns, 16), format 'B', columns at most 10
matches.distances  # shape (queries, columns), format 'd'
matches.counts  # shape (queries,)
matches[0]  # a tuple of `Match` struct sequences, one per hit for query zero
```

The breadth of the candidates is a per-call setting, so a recall sweep runs against one immutable index, and `stats` reports each call's `visited_members`, `computed_distances` and `restarts`.
`traversal=usearch.Traversal.SCAN` scores every entry exactly on RAM and NVMe handles, which gives such a sweep its ground truth.

### Filtered Search

A predicate admits keys while non-matching entries still route the traversal, so recall does not collapse at low selectivity.
It re-enters Python from the library's threads, so it runs under the GIL and serializes the walk.
A plain callable is asked about one `Key` at a time and is cheap, while `usearch.Batch(handler)` is asked once per traversal round about every candidate the round gathered, for handlers that pay per call:

```python
index.on(pool).search(queries, 10, predicate=lambda key: int(key) % 2 == 0)


def even(keys, admissions):  # a (count, 16) view of key bytes, and a (count,) view to write 1 into
    np.asarray(admissions)[:] = keys_to_integers(keys) % 2 == 0


index.on(pool).search(queries, 10, predicate=usearch.Batch(even))
index.on(pool).search(queries, 10, predicate=usearch.Batch(even, cost=usearch.PredicateCost.CHEAP))
```

Both views are valid only for the call, and the admissions start as rejections.

A `progress` handler is called with `(completed, total)` units, and `False` stops the call, except in `insert`, which claims every entry before its first report.

### Retrieval and Streaming

Read back what a key stores, walk every entry in batches with a cursor, or pull matches nearest-first from a stream until they grow too far:

```python
index.get(42)  # a (count, dimensions) `DenseVectors` of what is stored under it
cursor = index.cursor()  # entry scan, pulled in batches; `cursor([42])` walks out from key 42
arena = usearch.Arena(pool)  # One arena every pull rewinds, so each batch is consumed before the next
while batch := cursor.on(pool).next(1024, arena, links=True):  # each pull names its executor
    ...  # batch.keys, and batch.links as (offsets, keys) when asked; vectors come from `get`
with index.on(pool).search_stream(query) as stream:  # resumable best-first stream
    while pulled := stream.next(16, arena)[0]:  # one query of `Matches`, empty once drained
        if pulled[-1].distance > 0.3:
            break
```

A cursor keeps no executor: `cursor.next` runs on the calling thread, and `cursor.on(executor).next` blocks on that executor.
`index.on(executor).cursor()` answers that receiver at once, its walk's state on the executor's memory domain.
Every modality walks the same way, its `SequenceCursor`, `ShapesCursor` or `GeospatialCursor` pulling `DenseBatch` keys, and `sample` draws from each as it does here.
An absent key, a drained cursor and a drained stream all answer empty, falsy results.
A cursor or a stream releases its walk on `close()` or at the end of a `with` block.

### Refinement

`refine` re-selects the neighbors of every stored entry against the finished graph, so a cheap insertion pass and one refinement reach a better graph, in less total time, than one expensive insertion pass.

```python
while index.on(pool).refine(expansion_factor=128).verdict == usearch.RefineVerdict.IMPROVED:
    pass  # Loop until a round changes no entry's links, stalls or is stopped
```

The `RefineReport` counts the nodes re-selected and `changed`, the islands reconnected, the `neighborhoods` re-stitched and the links added and dropped, beside the `verdict` and the audits around the round.
A stopped round still re-links its islands before raising `CancelledError`, and a `usearch.DenseRefinePlan` passed as `plan=` continues it in the next call until `refine_plan_finish` closes it.

### Resharding

Gather several indexes into one, cut one between two empty targets, or recut an index's shards in place, all through `reshard`:

```python
first.on(pool).reshard([first, second, third], [first])  # gathers every entry into `first`
first.on(pool).reshard([first], [left, right], seed=7)  # cuts `first` between two empty targets
first.on(pool).reshard([first], [first], memory_domains=[], shard_capacity=10_000_000)  # recuts in place
```

Entries move with their links, then every target that took entries runs one round, answering its `RefineReport`; a source the targets do not name ends empty and stays the caller's.
A `usearch.DenseReshardPlan` resumes a stopped reshard as a refine plan does.

### Sampling

Draw 256 keys around a focus for a 3D view, each placed beside the keys already shown:

```python
drawn = index.on(pool).sample(256, shown=shown, shown_coordinates=xyz, focus=near, seed=42)
```

`sample` draws keys around `focus`, each hanging from a shown or earlier draw, and places them in three dimensions beside the `shown` keys.
The `Sample` holds `keys`, `entry_ordinals`, `parents` and `coordinates`, and a larger `wanted` under the same seed draws a superset.

### Sparse Multiplication

`multiply` reports __every__ pair the traversal scored rather than only the nearest: an approximate A × Bᵀ, dense in and sparse out, each product exact.
It needs an inner-product index, as `maxsim` and `attend` do, and the pairs come back ragged, with Apache Arrow offsets around them:

```python
inner = DenseIndex.init_ram(dimensions=256, metric=DenseMetric.INNER)
inner.on(pool).insert(np.arange(len(vectors)), vectors)
products = inner.on(pool).multiply(rows, 0)  # 0 keeps every pair; a bound keeps the first ones
offsets = np.asarray(products.offsets)  # (rows + 1,): left row `i` spans offsets[i] to offsets[i + 1]
columns = np.asarray(products.keys)  # (pairs, 16): which indexed entry each pair names
scores = np.asarray(products.scores)  # (pairs,): the exact products
row_keys, row_scores = products.query(0)  # one left row's pairs
```

### Late Interaction

`maxsim` scores multi-row queries against documents, each a key holding its token rows, summing every query row's best match within a key.
It answers the ragged run `multiply` does, one run of documents per query, largest first, and a zero `wanted` keeps every document scored.

```python
tokens = DenseIndex.init_ram(dimensions=128, metric=DenseMetric.INNER, values_per_key=32)
documents = tokens.on(pool).maxsim(query_tokens, 32, 10)  # 32 token rows per query, up to 10 documents
```

### Attention

`attend` is Flash Attention folded into the walk: every key the walk scores folds into each head's running maximum, partition and weighted value sum, with no top-k cut.
The index holds one layer's keys for one key-value head, `row_of` names the row of `values` each scored key reads, and with `head_count=8`, query row `t * 8 + h` is head `h` of token `t`.

```python
carry = np.zeros((len(queries), 2), dtype=np.float32)
row_of = {key: row for row, key in enumerate(context_keys)}.get  # a scored Key in, its row of `values` out
outputs = inner.on(pool).attend(
    queries, values, row_of, head_count=8, values_dtype=Scalar.BF16, outputs_dtype=Scalar.BF16, carry=carry
)
```

A `row_of` answering `None` raises `ShapeMismatchError`, and it runs under the GIL, while a VRAM arena, whose walk no Python callable can join, raises `DeviceError`.
The `carry` rows hold each query's largest logit and partition, so this branch recombines with another over the same queries, such as attention sinks or a dense recent window.

### Introspection

Count and test a key, describe the index, audit how much of its graph a search reaches, and list the kernel families this machine runs:

```python
index.count(42)  # entries sharing this key
42 in index  # the same question, as a membership test
len(index)  # stored entries
index.describe()  # a DenseIndexDescription: .metadata, .size, .capacity, .memory_usage, .cpu_class, .gpu_class, .shards_count
index.health()  # a DenseReachability: .audited, .reachable, .depth_from_root
usearch.capabilities_available()  # the kernel families this machine can run
```

`cpu_class_ceiling=` and `gpu_class_ceiling=` on a constructor, `view_*` or `load_*` name the newest class dispatch may pick, and the description reports the class picked.
Every docstring names the C symbol it calls, or says the method is Python-only.

## Sequence Indexes

`SequenceIndex` searches proteins, DNA, RNA and UTF-8 text, each under the metric made for it.
Its verbs and receivers are the dense ones, and a batch is a list of `str` or bytes-like objects, each `str` read as UTF-8.

```python
import numpy as np
from usearch import SequenceIndex, SequenceMetric
from usearch.keys import keys_to_integers

reads = SequenceIndex.init_ram(SequenceMetric.DNA_OVERLAP)
reads.insert([1, 2, 3], [b"ACGTTGCAAGGCTTAACCGGTTACGATCGA", b"GGCTTAACCGGTTACGATCGATTTGCAGCA", b"T" * 30])
matches = reads.search([b"TGCTGCAAATCGATCGTAACCGGTTAAGCC"], 2)
assert keys_to_integers(np.asarray(matches.keys)[0]).tolist()[0] == 2
assert np.asarray(matches.distances)[0, 0] == 0
```

The query is the reverse complement of the second read, so it comes back first at distance zero.

| Metric              | Sequences   | Score                             | Default costs               |
| :------------------ | :---------- | :-------------------------------- | :-------------------------- |
| `PROTEIN_ALIGNMENT` | proteins    | global alignment with linear gaps | BLOSUM62, gap 7             |
| `DNA_OVERLAP`       | DNA and RNA | shifted overlap¹                  | transitions at half², gap 2 |
| `UTF8_CONTAINMENT`  | UTF-8 text  | missing windows³                  | none                        |

> ¹ Also as the reverse complement.
> ² A transition costs half a transversion.
> ³ The share of the query's windows the stored side lacks, case-folded.

Costs come from `similarities`, any buffer of 256 × 256 signed bytes scoring raw bytes against each other, and a `gap` cost beside them; leaving both out keeps the metric's own, and a containment takes none.
`sketch_bytes` sets the bytes of the sketch in front of each stored sequence, a multiple of four, where zero takes the metric's default of 512 for protein alignment and UTF-8 containment.
A DNA overlap keeps no sketch and refuses any.
Inputs are raw bytes, which the library folds into classes itself, so there is nothing to pack.
`get` answers the stored form: packed class codes for proteins, class bytes for DNA, and case-folded UTF-8 for text.
A checkpoint records the classes and costs, so `load_*` and `view_*` take none.
`count` answers the entries under a key, and `get` answers them as an Apache Arrow tape in the arena, offsets beside the bytes end to end.

## Shape Indexes

`ShapesIndex` searches 3D point clouds of any size, like molecules, conformers and protein backbones, with Chamfer, Hausdorff, Gromov-Wasserstein and Wasserstein-Procrustes, all invariant to rotation, reflection, translation and point order, or with Warping-Procrustes, which keeps the order and the handedness of curves and poses.
`PROTEIN_SUPERPOSITION` and `RNA_SUPERPOSITION` compare ordered backbones, tell mirror images and reversed chains apart.
A batch is a list of `(points, 3)` matrices, which may differ in their point counts.

```python
import numpy as np
from usearch import Arena, ShapesIndex, ShapesMetric
from usearch.keys import keys_to_integers

generator = np.random.default_rng(42)
shapes = [generator.random((points, 3), dtype=np.float32) for points in (5, 9, 13)]
conformers = ShapesIndex.init_ram(ShapesMetric.HAUSDORFF)
conformers.insert([1, 2, 3], shapes)
assert conformers.describe().total_points == 27
matches = conformers.search(shapes[2], 1, Arena())
assert keys_to_integers(np.asarray(matches.keys)[0]).tolist() == [3]
```

A non-zero `points` freezes the count every shape holds, and `quantization` picks `Scalar.F16` or `Scalar.F32` storage.
`get` converts the points to its `outputs_dtype`, `Scalar.F32` by default, and returns each shape in the pose it was inserted in, as point offsets beside a `(points, 3)` matrix.

## Geospatial Indexes

`GeospatialIndex` searches observations on and above the Earth, like photos, video frames and sensor fixes, under nearness and view cones.
A batch is an `(N, 11)` float64 matrix: latitude and longitude in degrees, altitude and accuracy in metres, the heading, pitch, heading accuracy and field of view of the view cone, its range, and the first and last second it covers, NaN wherever nothing was recorded.

```python
import numpy as np
from usearch import Arena, GeospatialIndex
from usearch.keys import keys_to_integers

stops = np.full((3, 11), np.nan)  # Positions alone, every other field unrecorded
stops[:, 0] = [48.8566, 48.8656, 52.52]  # Latitudes
stops[:, 1] = [2.3522, 2.3522, 13.405]  # Longitudes
places = GeospatialIndex.init_ram()
places.insert([1, 2, 3], stops)
keys, _ = places.within(stops[0], Arena(), metres=2000.0).query(0)
assert sorted(keys_to_integers(np.asarray(keys)).tolist()) == [1, 2]  # The two Paris stops
```

`search` ranks the `wanted` nearest entries a `GeospatialRelation` admits, in chord metres, and `within` reports every entry inside the radius as one ragged run per query; `seconds=` widens each query's time interval.
`get` returns a key's observations within the stored rounding.
`GeospatialRelation.VISIBLE` tests lines of sight over the `terrain=` an index is created, loaded or viewed with, and raises `UnsupportedError` without one.
The terrain is a dict of the C fields: the `north_latitude_degrees` and `west_longitude_degrees` of cell [0, 0], the `row_step_degrees` and `column_step_degrees`, and either `heights`, a `(rows, columns)` float32 grid read in place, or a `callback(first_row, first_column, window)` filling a float32 window of a `rows` × `columns` grid on demand.
A raising callback goes to `sys.unraisablehook` and leaves its cells NaN, which never block a sight line, and the index holds either for as long as it lives.

## Apache Arrow

Every arena output speaks the Arrow PyCapsule protocol, exporting its rows or pairs in place, and every verb that takes rows or keys reads any object that speaks it back in place:

```python
import pyarrow as pa

vectors = index.get(42)  # a `DenseVectors`
column = pa.array(vectors)  # a fixed-size list over the arena's pages, which the capsule keeps alive
matches = index.search(column, 10)  # the same rows, read in place as queries
```

`usearch.DenseVectors`, `usearch.Matches` and `usearch.DenseProducts` answer `__arrow_c_array__`, `__arrow_c_device_array__` and `__arrow_c_stream__`, the device form carrying VRAM arenas as they are, and every matrix or key argument accepts an object answering `__arrow_c_array__` or `__arrow_c_stream__`, such as a `pyarrow` array, a chunked array or a `polars` series.
Keys travel as an `arrow.uuid` or `fixed_size_binary(16)` column, or as integers, which gather into 128-bit keys.
Sequences and shapes cross as Python values, so the tape converters stay unbound.

## Tooling

`usearch.io` reads and writes the `fbin` / `ibin` / `i8bin` matrix formats, and `usearch.eval` holds the recall harness, which takes the index or any blocking receiver:

```python
from usearch.eval import self_recall

stats = self_recall(index.on(pool))
print(stats.mean_recall, stats.mean_efficiency)
```

## Left Unbound

- `cursor` and `search_stream` on a `DeferredOn`: they open walks whose every pull blocks, so there is nothing to submit.
- `usearch_dense_metric_from_name`: `DenseMetric` is an `enum.IntEnum`, so `DenseMetric["ANGULAR"]` parses a name and no string ever reaches a verb.

## Design

- __Pure CPython over the C ABI.__
  A C verb `usearch_dense_<verb>` is a `<verb>` here, a type drops `usearch_` and `_t`, and enums are `enum.IntEnum` classes, never strings.
- __Deferred calls are awaitables.__
  `await` polls `usearch_outcome_status` and re-polls through `loop.call_soon` on the running loop, and `wait` blocks in `usearch_outcome_wait`.
- __Reference counting is the lifetime.__
  Releasing a `Deferred` waits for its call, a view keeps its result, arena and executor alive, and an arena refuses the next call while a view of it is exported.
- __Language idioms over parallel APIs.__
  The buffer protocol, DLPack, `in`, struct sequences, context managers and `+=` take the place of helper methods.
