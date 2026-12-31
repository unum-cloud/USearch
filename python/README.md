# USearch for Python

The bindings are pure CPython, with no PyBind11, no NanoBind, and no SWIG, and every modality forwards to the C library.
Every verb is a batch, and one vector is a one-row matrix, so a memory-mapped dataset reaches the index with no reshape and no copy.

## Installation

Install from PyPI, which ships wheels for Linux, macOS and Windows on x86 and Arm:

```sh
pip install usearch
```

They need CPython 3.12 or newer, and the extension itself never requires NumPy.
A residency or verb a build cannot serve raises the status the library answers.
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
from usearch import DenseIndex, DenseMetric, DType

index = DenseIndex.init_ram(
    dimensions=256,              # Scalars per vector
    metric=DenseMetric.ANGULAR,  # INNER, ANGULAR, EUCLIDEAN, HAMMING or JACCARD
    quantization=DType.BF16,     # The stored dtype: BF16...E2M3, I8, U8, U1X8
    connectivity=16,             # Connections per node; 0 derives it from the geometry
)

vectors = np.random.randn(10_000, 256).astype(np.float32)
index.reserve(len(vectors))                     # Optional capacity hint; inserts grow on demand
index.insert(np.arange(len(vectors)), vectors)  # On the calling thread

pool = usearch.Executor.for_ram()                   # The workers a receiver names
matches = index.on(pool).search(vectors[:100], 10)  # Blocking, on the pool, into memory the result owns
assert len(index) == 10_000
assert np.asarray(matches.distances).shape == (100, 10)
key, distance = matches[0][0]
assert distance < 0.001
```

`SequenceIndex`, `ShapesIndex` and `GeospatialIndex` take the same receivers, `refine` and `reshard`, each with its own pair of plan types, such as `usearch.ShapesRefinePlan` and `usearch.ShapesReshardPlan`.

## Dense Indexes

### Rows & DTypes

Inputs arrive through DLPack first, then PEP 3118 and `__array_interface__`, so a PyTorch, JAX or CuPy tensor needs no round-trip through NumPy, on the host or on its GPU.
Only a `DenseIndex` on a GPU reads an array in device memory, and every other index raises `DeviceError` for one.
Only the row stride may vary, and a `dtype=` names the scalar type a buffer cannot spell, such as `DType.BF16` over raw bytes.
In `get`, an `outputs_dtype=` names the scalar type the verb exports as, converted from storage.

### Apache Arrow

Every arena output speaks the Arrow PyCapsule protocol, exporting its rows or pairs in place, and every verb that takes rows or keys reads any object that speaks it back in place:

```python
import pyarrow as pa

stored = index.get(42)              # a `DenseVectors`
column = pa.array(stored)           # a fixed-size list over the arena's pages, which the capsule keeps alive
matches = index.search(column, 10)  # the same rows, read in place as queries
```

`usearch.DenseVectors`, `usearch.Matches` and `usearch.DenseProducts` answer `__arrow_c_array__`, `__arrow_c_device_array__` and `__arrow_c_stream__`, the device form carrying VRAM arenas as they are, and every matrix or key argument accepts an object answering `__arrow_c_array__` or `__arrow_c_stream__`, such as a `pyarrow` array, a chunked array or a `polars` series.
Keys travel as an `arrow.uuid` or `fixed_size_binary(16)` column, or as integers, which gather into 128-bit keys.
Sequences and shapes cross as Python values, so the tape converters stay unbound.

### Search

A ranked verb answers a `Matches` that reads through to three outputs in the arena, each row bounded by its count:

```python
stats = usearch.DenseTraversalStats()  # Overwritten by every call, summed with `+=`
matches = index.on(pool).search(queries, 10, expansion_factor=64, stats=stats)
matches.keys       # shape (queries, columns, 16), format 'B', columns at most 10
matches.distances  # shape (queries, columns), format 'd'
matches.counts     # shape (queries,)
matches[0]         # a tuple of `Match` struct sequences, one per hit for query zero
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
    admitted = np.asarray(admissions)
    admitted[:] = keys_to_integers(keys) % 2 == 0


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
arena = usearch.Arena(pool, residency=usearch.Residency.RAM)  # Rewound by every pull, so each batch is consumed before the next
while batch := cursor.on(pool).next(1024, arena, links=True):  # each pull names its executor
    ...  # batch.keys, and batch.links as (offsets, keys) when asked; vectors come from `get`
with index.on(pool).search_stream(query) as stream:  # resumable best-first stream
    while True:
        pulled = stream.next(16, arena)  # one query of `Matches`, empty once drained
        nearest = pulled[0]
        if not nearest or nearest[-1].distance > 0.3:
            break
```

A cursor keeps no executor: `cursor.next` runs on the calling thread, and `cursor.on(executor).next` blocks on that executor.
`index.on(executor).cursor()` answers that receiver at once, its walk's state on the executor's memory domain.
Every modality walks the same way, its `SequenceCursor`, `ShapesCursor` or `GeospatialCursor` pulling `DenseBatch` keys, and `sample` draws from each as it does here.
An absent key, a drained cursor and a drained stream all answer empty, falsy results.
A cursor or a stream releases its walk on `close()` or at the end of a `with` block.

### Sampling

Draw 256 keys around a focus for a 3D view, each placed beside the keys already shown:

```python
drawn = index.on(pool).sample(256, shown=shown, shown_coordinates=xyz, focus=near, seed=42)
```

`sample` draws keys around `focus`, each hanging from a shown or earlier draw, and places them in three dimensions beside the `shown` keys.
The `Sample` holds `keys`, `entry_ordinals`, `parents` and `coordinates`, and a larger `wanted` under the same seed draws a superset.

### Refinement

`refine` re-selects the neighbors of every stored entry against the finished graph, so a cheap insertion pass and one refinement reach a better graph, in less total time, than one expensive insertion pass.

```python
while index.on(pool).refine(expansion_factor=128).verdict == usearch.RefineVerdict.IMPROVED:
    pass  # Loop until a round changes no entry's links, stalls or is stopped
```

The `RefineReport` counts the nodes re-selected and `changed`, the islands reconnected, the `neighborhoods` re-stitched and the links added and dropped, beside the `verdict` and the audits around the round.
A stopped round still re-links its islands before raising `CancelledError`, and a `usearch.DenseRefinePlan` passed as `plan=` continues it in the next call until `refine_plan_finish` closes it.
A finish refused while another call holds the executor leaves the plan live for another try, and dropping the plan frees it, finished or not.

### Resharding

Gather several indexes into one, cut one between two empty targets, or recut an index's shards in place, all through `reshard`:

```python
first.on(pool).reshard([first, second, third], [first])  # gathers every entry into `first`
first.on(pool).reshard([first], [left, right], seed=7)  # cuts `first` between two empty targets
first.on(pool).reshard([first], [first], memory_domains=[], shard_capacity=10_000_000)  # recuts in place
```

Entries move with their links, then every target that took entries runs one round, answering its `RefineReport`; a source the targets do not name ends empty and stays the caller's.
A `usearch.DenseReshardPlan` resumes a stopped reshard as a refine plan does.

### Sparse Multiplication

`multiply` reports __every__ pair the traversal scored rather than only the nearest: an approximate A × Bᵀ, dense in and sparse out, each product exact.
It needs an inner-product index, as `maxsim` does, and the pairs come back ragged, with Apache Arrow offsets around them:

```python
inner = DenseIndex.init_ram(dimensions=256, metric=DenseMetric.INNER)
inner.on(pool).insert(np.arange(len(vectors)), vectors)
products = inner.on(pool).multiply(rows, 0)  # 0 keeps every pair; a bound keeps the first ones
offsets = np.asarray(products.offsets)       # (rows + 1,): left row `i` spans offsets[i] to offsets[i + 1]
columns = np.asarray(products.keys)          # (pairs, 16): which indexed entry each pair names
scores = np.asarray(products.scores)         # (pairs,): the exact products
row_keys, row_scores = products.query(0)     # one left row's pairs
```

### Late Interaction

`maxsim` scores multi-row queries against documents, each a key holding its token rows, summing every query row's best match within a key.
It answers the ragged run `multiply` does, one run of documents per query, largest first, and a zero `wanted` keeps every document scored.

```python
tokens = DenseIndex.init_ram(dimensions=128, metric=DenseMetric.INNER, values_per_key=32)
documents = tokens.on(pool).maxsim(query_tokens, 32, 10)  # 32 token rows per query, up to 10 documents
```

### Introspection

Count and test a key, describe the index, audit how much of its graph a search reaches, and list the kernel families this machine runs:

```python
index.count(42)  # entries sharing this key
42 in index  # the same question, as a membership test
len(index)  # stored entries
index.describe()  # a DenseIndexDescription: .metadata, .size, .capacity, .memory_usage, .cpu_class, .gpu_class, .shards_count
index.health()  # a DenseReachability: .audited, .reachable, .depth_from_root
usearch.capabilities_available  # the kernel families this machine can run
```

`cpu_class_ceiling=` and `gpu_class_ceiling=` on a constructor, `view_*` or `load_*` name the newest class dispatch may pick, and the description reports the class picked.
Every docstring names the C symbol it calls, or says the method is Python-only.

## Sequence Indexes

`SequenceIndex` searches proteins, DNA, RNA and UTF-8 text, each under the metric made for it.
Its verbs and receivers are the dense ones, and a batch is a list of `str` or bytes-like objects, each `str` read as UTF-8.

```python
from usearch import SequenceIndex, SequenceMetric

reads = SequenceIndex.init_ram(SequenceMetric.DNA_OVERLAP)
reads.insert([1, 2, 3], [b"ACGTTGCAAGGCTTAACCGGTTACGATCGA", b"GGCTTAACCGGTTACGATCGATTTGCAGCA", b"T" * 30])
matches = reads.search([b"TGCTGCAAATCGATCGTAACCGGTTAAGCC"], 2)
nearest = matches[0][0]
assert (int(nearest.key), nearest.distance) == (2, 0)
```

The query is the reverse complement of the second read, so it comes back first at distance zero.

| Metric              | Sequences   | Score                             | Default costs                |
| :------------------ | :---------- | :-------------------------------- | :--------------------------- |
| `PROTEIN_ALIGNMENT` | proteins    | global alignment with linear gaps | BLOSUM62, gap 7              |
| `DNA_OVERLAP`       | DNA and RNA | shifted overlap ¹                 | transitions at half ², gap 2 |
| `UTF8_CONTAINMENT`  | UTF-8 text  | missing windows ³                 | none                         |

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

generator = np.random.default_rng(42)
shapes = [generator.random((points, 3), dtype=np.float32) for points in (5, 9, 13)]
conformers = ShapesIndex.init_ram(ShapesMetric.HAUSDORFF)
conformers.insert([1, 2, 3], shapes)
assert conformers.describe().total_points == 27
matches = conformers.search(shapes[2], 1, Arena())
assert [int(match.key) for match in matches[0]] == [3]
```

A non-zero `points` freezes the count every shape holds, and `quantization` picks `DType.F16` or `DType.F32` storage.
`get` converts the points to its `outputs_dtype`, `DType.F32` by default, and returns each shape in the pose it was inserted in, as point offsets beside a `(points, 3)` matrix.

## Geospatial Indexes

`GeospatialIndex` searches observations on and above the Earth, like photos, video frames and sensor fixes, under nearness and view cones.
A batch is an `(N, 11)` float64 matrix: latitude and longitude in degrees, altitude and accuracy in metres, the heading, pitch, heading accuracy and field of view of the view cone, its range, and the first and last second it covers, NaN wherever nothing was recorded.

```python
import numpy as np
from usearch import Arena, GeospatialIndex
from usearch.keys import keys_to_integers

stops = np.full((3, 11), np.nan)         # Positions alone, every other field unrecorded
stops[:, 0] = [48.8566, 48.8656, 52.52]  # Latitudes
stops[:, 1] = [2.3522, 2.3522, 13.405]   # Longitudes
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

## Keys

Keys are 128 bits wide and render as lowercase dashed UUIDs, so `Key(42)` prints as `00000000-0000-0000-0000-00000000002a`.

```python
import uuid
from usearch import Key

Key(42)                                      # from an integer
Key("00000000-0000-0000-0000-00000000002a")  # from the dashed rendering
Key(uuid.uuid4())                            # from a `uuid.UUID`
```

A key equals and hashes as the integer or `uuid.UUID` it reads as, and pickles as its sixteen bytes.
No NumPy dtype holds a 128-bit integer, so batch keys travel as big-endian sixteen-byte rows, an `(N, 16)` buffer of `uint8`, and `usearch.keys` holds `integers_to_keys` and `keys_to_integers` for keys that are entry numbers.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#keys).

## Residency

Where the payload lives is the constructor you call rather than a keyword you pass, one per C lifecycle verb and residency:

```python
DenseIndex.init_ram(256, memory_domains=[0, 1])                      # Empty, one shard per NUMA node
DenseIndex.init_vram(256, devices=[0, 1])                            # Empty, one shard per device
DenseIndex.load_vram("index.safegraphs", devices=[0, 1])             # Uploaded from a checkpoint
DenseIndex.view_nvme("index.safegraphs.json", paths=["/mnt/nvme0"])  # Served in place from disk
```

`dimensions`, `metric` and `quantization` stay positional, and the rest is keyword-only, including the one residency arm a constructor accepts; another's, such as `devices` to `init_ram`, raises a `TypeError`.
A VRAM index names its `devices`, and an empty list raises `InvalidArgumentError`.
`key_table_limit` budgets the bytes of an NVMe view's key table, and without one, `count`, `get`, `sample`, `maxsim` and hinted searches raise `UnsupportedError`.
`close()`, or the end of a `with` block, waits out the calls in flight, then releases the index's memory and files at once.
Later calls on it, and on cursors, plans and streams made from it, raise `UninitializedError`, and closing twice does nothing.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#residency).

## Serialization

Save an index to one `.safegraphs` file, then load it back as a new mutable index, or serve it in place without copying:

```python
index.on(pool).save("index.safegraphs")
copy = DenseIndex.load_ram("index.safegraphs", executor=pool)  # A new, mutable index in host memory
view = DenseIndex.view_ram("index.safegraphs")                 # Served in place, read-only
```

Loading fans out over its `executor=` or reads on the calling thread.
`metadata_read` answers a `DenseMetadata` whose fields are the geometry every empty constructor takes, never the residency.
`save_buffer` writes one monolith of every shard into its arena, and `load_ram_buffer` and `metadata_read_buffer` read one back from any buffer.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#serialization).

## Receivers & Deferred Calls

The index runs a verb on the calling thread, `index.on(executor)` answers a `usearch.On` whose verbs block on that executor, and `index.deferred(executor)` a `usearch.DeferredOn` whose verbs submit there and answer a `usearch.Deferred`.
The receiver's type alone chooses the completion, so all three offer the same verbs with the same arguments, and no verb takes an `executor=` keyword.

```python
async def nearest(pool):
    call = index.deferred(pool).search(queries, 10)  # a usearch.Deferred, submitted now
    call.status                                      # usearch.Status.DEFERRED until final
    return await call                                # or, outside a coroutine: call.wait()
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
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#receivers--deferred-calls).

## Executors

An executor owns host threads or device streams, and an index owns entries, so one pool serves several indexes and the cost of spawning shows at the line that spawns.
There is a constructor per residency:

```python
pool = usearch.Executor.for_ram(threads=8, memory_domains=[0, 1])  # 0 threads derives from the hardware
device_pool = usearch.Executor.for_vram(devices=["cuda:0", 1])     # One host thread, one stream per device
disk_pool = usearch.Executor.for_nvme(threads=8, paths=["/mnt/nvme0", "/mnt/nvme1"])
pool.drain(usearch.Mood.SPINNING)  # Waits, then keeps idle workers hot
```

`usearch.gpu_devices` lists the GPUs this process can drive, and `devices` takes its entries, their positions in it or names such as `"cuda:0"`, here and in every index constructor.
Listing opens every GPU, while an executor or an index on a named one, such as `"cuda:1"`, opens only that one.
`memory_domains` are the NUMA nodes the threads stay local to, and `for_nvme` opens one submission ring per worker.
The index and its receivers never change after they are made, so threads share them freely, and the extension declares `Py_MOD_GIL_NOT_USED` for free-threaded builds.
Callbacks of a call on a pool run on the pool's threads under the GIL.
`close()` or the end of a `with` block closes an executor: receivers naming it refuse calls afterwards with `UninitializedError`, while its threads or streams are freed at once and results in its arenas stay readable.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#executors).

## Arenas

Every output whose length only the call knows lands in a `usearch.Arena`, and the verb answers a view over it without copying.
A call given no arena makes one in RAM that only its result holds, so that result lives as long as you keep it and NumPy reads it in place, on a GPU executor too.
A copy still running out of a result, such as PyTorch's `.cuda(non_blocking=True)`, must finish before the result is dropped.
Passing an arena opts into reuse, and `usearch.Arena()` makes host pages for the calling thread.
An arena of an executor names its residency, or raises `InvalidArgumentError`: `usearch.Arena(executor, residency=usearch.Residency.RAM)` makes host memory, page-locked for a GPU executor, whose calls copy their outputs there before they are final, and `usearch.Residency.VRAM` leaves them on the device.
An arena holds its executor, whose `close()` still releases the threads at once.

```python
fetched = usearch.Arena()                      # One arena, rewound by every `get`
matches = index.search(query, 10)  # The matches own their memory
for key, _ in matches[0]:
    rerank(np.array(index.get(key, fetched)))  # A copy, so the next `get` may rewind
```

A result must be copied, with `np.array(...)`, or dropped before the next call on its arena.
A result of an earlier call raises `ValueError` once read, and while a view of one is exported, such as a `memoryview`, a NumPy array, a DLPack tensor, an Arrow array or a read `__cuda_array_interface__`, the next call raises `ContendedError`, which is also a `BufferError`.
`arena.close()`, which leaving `with Arena() as arena:` calls, frees the memory at once, and raises `ContendedError` too while such a view is alive.
Every view exports `__dlpack__`, so `torch.from_dlpack(vectors)` takes it in place, and VRAM views also export `__cuda_array_interface__`.
Results in RAM name the CPU as their DLPack and Arrow device, `(1, 0)` in DLPack, even in the page-locked memory of a GPU executor.
`arena.residency` says where it lives: over CUDA or ROCm device memory the buffer protocol raises `BufferError`, and the accessors that read on the host, such as `matches[0]`, raise `DeviceError`.
Sequence, shape and geospatial searches and the cursors of every index stage their outputs on the host and accept `Arena()` even on a GPU executor, while the dense calls that compute on the device take an arena of their executor, in either residency.
`search` answers a `usearch.Matches`, `get` a `usearch.DenseVectors`, a cursor's batches a `usearch.DenseBatch`, `multiply` and `maxsim` a `usearch.DenseProducts`, and `save_buffer` a `usearch.Monolith`.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#arenas).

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
- `CONTENDED` → `ContendedError`, a `BufferError`
- `CANCELLED` → `CancelledError`
- `UNSUPPORTED` → `UnsupportedError`, a `NotImplementedError`
- `INVALID_ARGUMENT` → `InvalidArgumentError`, a `ValueError`

Arguments the binding refuses raise at the call, while the engine's refusals of a deferred call raise at `await` or `wait()`, as many times as they are asked.
Enum options take their members, and the binding converts any `int` without checking it, so a value no member holds raises the engine's `InvalidArgumentError`.
An exception escaping a `progress` or `predicate` callback goes to `sys.unraisablehook`, and the callback answers cancel, or rejects its key.
The rules every binding shares are in the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#errors).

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

### Tooling

`usearch.io` reads and writes the `fbin` / `ibin` / `i8bin` matrix formats, and `usearch.eval` holds the recall harness, which takes the index or any blocking receiver:

```python
from usearch.eval import self_recall

stats = self_recall(index.on(pool))
print(stats.mean_recall, stats.mean_efficiency)
```
