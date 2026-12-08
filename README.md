<h1 align="center">USearch</h1>
<h3 align="center">
One Proximity Graph for Search, Sparse Products &amp; Attention<br/>
across RAM, VRAM &amp; NVMe
</h3>
<br/>

<p align="center">
<a href="https://discord.gg/4mxGrenbNt"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/discord.svg" alt="Discord"></a>
&nbsp;&nbsp;&nbsp;
<a href="https://www.linkedin.com/company/unum-cloud/"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/linkedin.svg" alt="LinkedIn"></a>
&nbsp;&nbsp;&nbsp;
<a href="https://twitter.com/unum_cloud"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/twitter.svg" alt="Twitter"></a>
&nbsp;&nbsp;&nbsp;
<a href="https://www.unum.cloud/blog"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/blog.svg" alt="Blog"></a>
&nbsp;&nbsp;&nbsp;
<a href="https://github.com/unum-cloud/USearch"><img height="25" src="https://github.com/unum-cloud/.github/raw/main/assets/github.svg" alt="GitHub"></a>
</p>

<p align="center">
Dense Vectors • Sequences • Shapes • Geospatial Sets
<br/>
<a href="https://github.com/unum-cloud/USearch/blob/main/cpp/README.md">C++</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/c/README.md">C</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/python/README.md">Python</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/rust/README.md">Rust</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/javascript/README.md">JavaScript</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/golang/README.md">Go</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/swift/README.md">Swift</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/java/README.md">Java, Kotlin &amp; Scala</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/csharp/README.md">C#</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/zig/README.md">Zig</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/mojo/README.md">Mojo</a> •
<a href="https://github.com/unum-cloud/USearch/blob/main/wolfram/README.md">Wolfram</a>
<br/>
<a href="https://www.unum.cloud/docs/usearch">Documentation</a> •
<a href="https://www.unum.cloud/engines/usearch">Overview</a>
<br/>
Linux • macOS • Windows • FreeBSD • iOS • Android • WASI
<br/>
x86 • Arm • RISC-V • Power • WebAssembly • CUDA • ROCm • Metal
</p>

---

USearch is an open-source proximity-graph index for nearest-neighbor search over dense vectors, sequences, shapes & geospatial sets.
The same graph serves as a sparse operand, folding sparse matrix products, MaxSim scoring & softmax attention into its traversal, and one checkpoint opens in RAM, VRAM or on NVMe without being rewritten.
Its core is a set of header-only C++ 23 templates, whose in-RAM basic tier needs only the standard library, a commitment to lightweight systems.
[ClickHouse][clickhouse-code], [DuckDB][duckdb-docs], [ScyllaDB](https://github.com/scylladb/vector-store) & [YugabyteDB][yugabyte-code] embed it for vector search.

- ✅ __One Vector Index, Three Goals__ - Search, Sparse Matrix Multiplications, & Flash Attention folded into the graph walk.
- ✅ __Many Modalities__ - Dense Vectors, Sequences, Shapes, & Geospatial Sets in every binding, with all but Dense still [experimental](#experimental-parts).
- ✅ __Three Residencies__ - RAM, VRAM, & NVMe, exchanging portable [SafeGraphs](https://github.com/unum-cloud/USearch/blob/main/docs/format.md) files.
- ✅ __128-bit Keys__ - Built around UUIDs for large-scale systems, with several vectors allowed under one key.
- ✅ __Atomic Visibility__ - RAM insertion batches publish complete entries & keys behind each shard's watermark.
- ✅ __Concurrent Mutability__ - RAM queries overlap indexing & refinement, which take turns with each other.
- ✅ __14 Programming Languages__ - From IoT & mobile to GPU neoclouds, through one C ABI & a lower-level C++ core.

One of the most important features of USearch is using the hardware your machine already has, but most software leaves idle.
Even SIMD, the most vanilla of those features, often means multiplying dense `f32` vectors with AVX2.
For USearch, it meant developing one of the largest collections of mixed-precision numerical kernels & algebraic transforms in [NumKong][numkong]: `i8` dot-products with `i32` accumulation, packed single-bit arithmetic, & FP8 computations on CPUs that have no native FP8 instructions.
In slightly more detail:

- ✅ __SIMD__ - AVX2, WASM v128, LASX, AVX-512, NEON, RVV, Power VSX, Intel AMX, Arm SME, & Power MMA across NumKong's kernel collection.
- ✅ __Extended Atomics__ - Beyond the standard libraries of C++, Rust, or Zig, with [verification models](https://github.com/unum-cloud/USearch/blob/main/verification/README.md) for the index's concurrent protocols.
- ✅ __GPGPU__ - Generation-specific kits for NVIDIA Ampere, Ada, Hopper, Blackwell, & Blackwell RTX, AMD CDNA 3-5 through ROCm, & Apple GPUs through Metal, with GPUDirect Storage between NVMe drives and GPU memory.
- ✅ __I/O Mechanisms__ - Blocking POSIX reads, Windows overlapped I/O, Linux AIO, `io_uring`, & SPDK in the storage engines.
- ✅ __Memory Pinning__ - Explicit NUMA placement for shards & workers; linking a different allocator doesn't place the graph near the threads walking it.

That barely begins to describe how many flavors of AVX-512 USearch distinguishes & dispatches under the hood.
The [templates guide](https://github.com/unum-cloud/USearch/blob/main/include/usearch/README.md) goes deeper into the kits, residency layers, & core components you can use beyond the default public API.
The [verification notes](https://github.com/unum-cloud/USearch/blob/main/verification/README.md) cover the ordering & publication rules that a language's memory-safety guarantees alone cannot establish.

[clickhouse-code]: https://github.com/ClickHouse/ClickHouse/pull/53447
[clickhouse-docs]: https://clickhouse.com/docs/en/engines/table-engines/mergetree-family/annindexes
[duckdb-docs]: https://duckdb.org/2024/05/03/vector-similarity-search-vss.html
[yugabyte-code]: https://github.com/yugabyte/yugabyte-db/blob/366b9f5e3c4df3a1a17d553db41d6dc50146f488/src/yb/vector_index/usearch_wrapper.cc
[numkong]: https://github.com/ashvardanian/NumKong
[stringzilla]: https://github.com/ashvardanian/StringZilla
[forkunion]: https://github.com/ashvardanian/ForkUnion
[faiss]: https://github.com/facebookresearch/faiss
[cuvs]: https://github.com/rapidsai/cuvs

## Performance

Cross-engine comparisons need matched datasets, recall, hardware, & query batches.
[RetriEval](https://github.com/ashvardanian/RetriEval) compares USearch with [FAISS][faiss], [cuVS][cuvs], & full database products through one harness.

On one NVIDIA B300 SXM6, SIFT 100M builds at __431,520 vectors/s__ & searches at __604,490 QPS__, with `u8` storage & Euclidean distance.
On 192 AWS Graviton5 cores, it builds at __161,952 vectors/s__ & searches at __173,823 QPS__, while [FAISS][faiss] HNSW builds at __84,536__ & searches at __178,600__.
Their 1-recall@10, the share of queries whose true nearest neighbor is among ten results, is __0.9913__, __0.9925__ & __0.9917__ respectively.
The [benchmark tables](https://github.com/unum-cloud/USearch/blob/main/bench/README.md#100m) record each row's expansions.

## Quickstart

The example below is in Python, whose wheels on PyPI cover Linux, macOS and Windows on x86 and Arm:

```sh
pip install usearch
```

Index ten thousand vectors, then search the first hundred of them on an executor, into memory the results own:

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

vectors = np.random.rand(10_000, 256).astype(np.float32)
index.reserve(len(vectors))  # Optional capacity hint; inserts grow on demand
index.insert(np.arange(len(vectors)), vectors)  # On the calling thread

pool = usearch.Executor.for_ram()  # The workers a receiver names
matches = index.on(pool).search(vectors[:100], 10)  # Blocking, on the pool; pass an Arena to reuse memory
assert len(index) == 10_000
assert np.asarray(matches.distances).shape == (100, 10)
key, distance = matches[0][0]
assert distance < 0.001
```

Most calls name an Index, an Executor for scheduling, & an Arena for outputs whose size grows with the input.
Typed buffers cross the ABI directly; arenas own the returned buffers & can be reused once their results are consumed.
Every binding's guide opens with its own Quickstart: [C](https://github.com/unum-cloud/USearch/blob/main/c/README.md#quickstart), [C++](https://github.com/unum-cloud/USearch/blob/main/cpp/README.md#quickstart), [Python](https://github.com/unum-cloud/USearch/blob/main/python/README.md#quickstart), [Rust](https://github.com/unum-cloud/USearch/blob/main/rust/README.md#quickstart), [JavaScript](https://github.com/unum-cloud/USearch/blob/main/javascript/README.md#quickstart), [Go](https://github.com/unum-cloud/USearch/blob/main/golang/README.md#quickstart), [Swift](https://github.com/unum-cloud/USearch/blob/main/swift/README.md#quickstart), [Java](https://github.com/unum-cloud/USearch/blob/main/java/README.md#quickstart), [C#](https://github.com/unum-cloud/USearch/blob/main/csharp/README.md#quickstart), [Zig](https://github.com/unum-cloud/USearch/blob/main/zig/README.md#quickstart), [Mojo](https://github.com/unum-cloud/USearch/blob/main/mojo/README.md#quickstart) & [Wolfram](https://github.com/unum-cloud/USearch/blob/main/wolfram/README.md#quickstart).
See [contributing](https://github.com/unum-cloud/USearch/blob/main/CONTRIBUTING.md) for building from source, & [benchmarks](https://github.com/unum-cloud/USearch/blob/main/bench/README.md) for measuring it.

## Architecture

An index dispatches on its Modality, Residency, stored scalar type, metric, & available hardware.
The build selects the kernel families it includes; runtime detection picks the newest CPU, GPU, & NVMe classes the machine admits, unless the caller pins one.
A description reports the classes an index dispatches as & the `shards_count` it spans.
The graph & its traversal are templated on those kits, so a walk inlines the matching vector loads, dot-products, norms, atomics, & wait instructions together.

### Residency

__RAM__ shards follow memory domains, __VRAM__ shards follow devices, & __NVMe__ views follow checkpoint parts.
Sharding partitions the indexed entries rather than replicating the entire graph.
[SafeGraphs](https://github.com/unum-cloud/USearch/blob/main/docs/format.md) holds the keys, vectors, norms, & links between those layers.

The useful unit of parallelism changes with residency.
CPU workers overlap independent walks; GPU warps cooperate on their candidates & vector fragments; NVMe workers keep many pending walks alive while reads complete.
Blackwell kits score candidate batches in `mma.sync` tiles fed by 256-bit loads, while storage walks explicitly yield the reads they need next.
`io_uring` submits those reads through kernel-managed rings; SPDK uses user-space storage drivers & polling.
The traversal's latency hiding depends on keeping useful work ready between memory accesses, device instructions, or I/O completions.

`search_if` makes sense in RAM & NVMe because a host predicate can admit results while excluded entries still route the walk.
An arbitrary host callback cannot run inside a device-resident GPU traversal.
`insert` grows RAM & VRAM indexes; NVMe views serve immutable parts, with separate build & refinement operations writing new parts.
See the [templates guide](https://github.com/unum-cloud/USearch/blob/main/include/usearch/README.md) for the layers & the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md) for the verbs served by each residency.

### Modalities

| Modality            | Inputs                        | Similarities & Distances           | Status            |
| :------------------ | :---------------------------- | :--------------------------------- | :---------------- |
| __Dense Vectors__   | Equal-width rows or bit sets¹ | Inner-Product, Angular, & 3 more²  | RAM, VRAM, & NVMe |
| __Sequences__       | Byte strings & UTF-8 text     | Alignment, containment, & overlap³ | Experimental⁴     |
| __Shapes__          | 3D point clouds of any size   | Chamfer, Hausdorff, & 5 more⁵      | Experimental⁴     |
| __Geospatial Sets__ | Observations⁶                 | Near, visible, sees, & seen        | Experimental⁷     |

> ¹ Numeric rows of one width, or packed bit sets.
> ² Euclidean, Hamming, & Jaccard.
> ³ Global alignment, window containment, & shifted overlap.
> ⁴ In every binding, on NVIDIA, AMD, & Apple GPUs too.
> ⁵ Wasserstein-Procrustes, Gromov-Wasserstein, Warping-Procrustes, & protein & RNA backbone superposition.
> ⁶ Positions, view cones, & time.
> ⁷ In every binding, on NVIDIA & AMD GPUs too.

### Building Indexes

Indexes are built in two very different regimes, & USearch keeps them as separate operations.
Insertion is online & greedy: each entry commits to its neighbors once, against the graph as it stands.
Refinement & absorption are macro-level: they revisit entries already in the graph, judge the graph as a whole, & may spend more compute per entry in exchange for throughput.
A workflow that bulk-indexes first & bulk-serves later should run both; a workflow that streams entries into a live index may never refine at all.

#### Incremental Insertions

`insert` walks the graph from its entry points with a beam as wide as the expansion, picks a diverse subset of what the walk scored, & back-links each pick to the new entry.
It answers one question per entry - the approximate nearest neighbors of a new point in a fixed graph - so its cost is one latency-bound walk per entry, & entries become searchable as soon as their batch publishes.
The greediness is the price: the first entries chose their neighbors from a small graph, & no insertion revisits them.
A narrow insertion expansion ingests cheaply & leaves picks a wider walk would improve on.
An index grows as it inserts; `reserve` is only a hint of the capacity to come.

#### Macro-Level Refinements

`refine` makes every entry findable.
It solves a different problem from insertion: building an approximate nearest-neighbor graph over every entry at once, plus the global properties no single walk can see.

- __Navigability is the goal.__
  A reachable entry is not enough: a greedy search, starting where searches start, must arrive at it.
- __Fewer islands.__
  Every strong component outside the root's is an island, and re-stitching islands into the root's component is the core of a round, so the island count is what it drives down.
- __Diagnose all, re-stitch all.__
  One sweep that computes no distance measures every entry; one streamed pass then gathers every entry into a neighborhood of near entries.
- __Scan, never guess.__
  Neighborhoods come from streaming the stored entries past a pack of drawn hubs, many at once.
  A sequential scan costs far less than the random reads a walk makes, so no walk decides what an entry may link to.
- __Mend the neighborhood.__
  A neighborhood is re-stitched as a unit, every entry against every other, in one core's cache.
  A tiled many-to-many kernel computes far more distances per byte it loads than one query against many, so the round spends that compute.
- __Keep the diverse, leave the rest free.__
  An entry keeps the links that lead somewhere new; a slot no such link claims stays empty.
- __Reach never shrinks.__
  A link is dropped only while an entry of smaller depth still links to its target.
- __Chance, not position.__
  Hubs are seeded draws, new each round, so no entry's fate rests on where it is stored.
- __Nothing to tune.__
  Every size comes from the graph or the device: its connectivity, the cache a core has.
- __Says when it is done.__
  Each round reports what it found and changed, and whether another can help.
- __Watchable, stoppable, resumable.__
  Every phase reports its progress; a stop keeps the work done and leaves a graph that saves; a plan resumes where it stopped.
- __One writer, readers never wait.__
  On NVMe a plan rewrites a private copy of a part and publishes it whole.
- __Move, then rounds.__
  Resharding moves entries with their links and rewrites links only within the parts it moves, then runs rounds; none walks.

A round opens with a health check from a root, measuring every entry's component, in-links & depth without a distance, & a heal links each island it names to the root's component, again without a distance.
The round then draws about the square root of the neighborhoods it needs as hubs & streams every stored entry past them once, so each entry joins the neighborhood of its nearest hub; a neighborhood over its capacity, what one core's cache holds, draws hubs among its own entries & gathers again, so each entry scores about twice that square root rather than a whole pack, & one whose entries all tie, as duplicates do, is cut into pieces by ID.
Each neighborhood is then re-stitched in one core's cache: every entry is scored against every other, & each keeps the diverse links among its own & its nearest neighborhood-mates, leaving the other slots empty.
A closing health check from the same root decides the verdict: converged once a round changes no entry's links, improved while it changes some, stalled when full entries leave no slot to lower anything that stands, & stopped when the caller stopped it.
Every residency runs the same round with the same phases, report & verdicts: RAM on the executor's cores, NVIDIA, AMD & Apple GPUs on their devices, & NVMe one part at a time, in RAM when the part fits or streamed from the drives when it does not.
Like compaction in a database, refinement is optional & never changes what the index contains, only how well it is connected, & it must never lower recall.

#### Resharding

`reshard` moves the entries of its sources into its targets, keeps their links, & runs one round on every target that took entries, which heals what arrived into the target's graph without a distance & re-stitches the neighborhoods they share.
Several sources into one target is a gather: the other sources end empty & stay the caller's to free.
One source into several targets is a cut into graph-local parts, each grown from a seeded root over the links.
One index as its own only source & target is a recut in place: shards hold at most about 4 billion entries, so a collection past that size grows by adding shards, & a recut packs small shards into larger ones while each stays under the bound.
NVMe parts are immutable, so a reshard writes new parts beside the manifests & leaves every index serving its own until the manifests are replaced.
Like a refinement, a reshard is watchable, stoppable & resumable: the handler reports & cancels the closing rounds, never a move, & a plan carries a stopped reshard into the next call, which moves what is still pending & continues the rounds.
While the plan lives, every index it names admits no insertion & no save.

## Dense Modality

Each shard supports up to roughly __4 billion entries__ through 32-bit internal node IDs.
Public keys remain 128-bit UUIDs; adjacency lists store those compact node IDs rather than repeating UUIDs on every edge.
Several shards extend the collection beyond one shard's address space: `shard_capacity` bounds each, & a full generation of shards opens a new one on the same memory domains or devices.

`USEARCH_DENSE_DTYPES` lists the storage types a build compiles, & the rest answer `usearch_status_unsupported_k`.
The default four are `bf16`, `u1x8`, `i8`, & `e4m3`; the full eleven add `f16`, `u8`, `e5m2`, `i4x2`, `u4x2`, `e3m2`, & `e2m3`.
Inputs can arrive as `f32` or `f64` & convert on ingestion.
Bit sets suit fingerprints; byte integers suit quantized embeddings; `e4m3` & `bf16` offer floating-point range at different memory costs.

Most dense measures reuse a dot-product & precomputed norms.
Squared Euclidean distance is $\lVert a\rVert^2 + \lVert b\rVert^2 - 2\langle a,b\rangle$; Angular distance derives from the normalized product; packed-bit intersections yield Hamming & Jaccard distances.
Geometry freezes when the index opens, while the graph's population grows.
`refine` improves its links & `health` checks reachability, making islands visible in the same reports that measure recall & throughput.

### Search & MaxSim

`search` returns keys & distances from the walk's retained candidates.
`search_if` applies a result-admission predicate without severing the routing paths through rejected nodes.
Expansion controls the candidates, & connectivity controls the adjacency width; neither promises an exact nearest neighbor.

`maxsim` ranks multi-vector documents, with token rows sharing one document key.
For query tokens $q_i$ & document tokens $d_j$, it sums each query token's best similarity: $\sum_i \max_j \langle q_i,d_j\rangle$.
The implementation walks the query rows to nominate documents, sharing the graph machinery with ordinary retrieval, then scores every token row of each nominated document exactly.
Each query lands a ragged run of its best `wanted` documents, or of every scored document when `wanted` is zero.
This avoids flattening a document's token geometry into one pooled vector.

### Sparse Linear Algebra

Sparsity appears at several levels: fixed patterns in Tensor Cores, routed experts in MoE models, & structured operators in State Space Models.
USearch adds a data-dependent computation mask to an $M \times N \times K$ product: __Dense M, Sparse N, Dense K__.
The $M$ query rows choose a subset of the $N$ indexed rows through the graph, while each chosen product consumes all $K$ stored coordinates.

`multiply` exposes those products as a graph-selected portion of $A B^{\mathsf{T}}$.
It returns every pair scored by the traversal, including candidates the nearest-neighbor walk rejected, subject to an optional output bound.
Products are computed over the stored representation; unvisited entries remain unknown.
The returned offsets delimit query rows, keys identify the selected indexed rows, & scores contain their dot-products.

Exporting entries is one use of the walk.
A custom C++ fold can accumulate $\sum_{j\in S(q)} \langle q,b_j\rangle v_j$ directly, avoiding the product tape & its key exports.
With $v_j = w_j b_j$, a fixed selected set defines a sparse bilinear operator $B_S^{\mathsf{T}} W B_S$; applying a final vector forms $x^{\mathsf{T}} B_S^{\mathsf{T}} W B_S q$.
When the graph chooses $S(q)$ from the query, the resulting operation is adaptive rather than globally linear.

An index-to-index `join` could add sparsity along $M$ as well; that public operation is planned.
Sparsity along $K$ needs a compatible custom metric & representation through the core C++ components, beyond the current dense public API.

### Subquadratic Attention

`attend` folds values into an online Softmax as the graph scores keys.
Every scored key contributes, including keys outside the retained nearest-neighbor candidates.
The fold maintains a running maximum, partition, & weighted value sum, so it materializes neither a full score matrix nor an intermediate top-k selection.
Several query heads share one traversal & one value lookup, with separate accumulators per head.

For the scored set $S(q)$, the output is $\frac{\sum_{j\in S(q)} \exp(s_j-m)v_j}{\sum_{j\in S(q)} \exp(s_j-m)}$.
It is normalized over that set & approximates full attention; the unvisited mass determines the remaining error.
The maximum, partition, & weighted sums can merge across shards without averaging already-normalized outputs.

With $T$ queries, $H$ heads, width $D$, & $W$ scored keys per query, the attention work scales with $T H W D$ instead of $T H N D$ for a dense scan.
That becomes subquadratic when $W$ grows sublinearly with the indexed population $N$.
Construction & maintenance have their own cost, & neither arbitrary data nor arbitrary attention distributions guarantee a small $W$ at a chosen accuracy.

## Sequence Modality

A metric names what the sequences are: `protein_alignment` scores global alignments, `dna_overlap` aligns reads sliding over each other on either strand, & `utf8_containment` finds the text holding most of a query's windows, in any case, & the C interface exports them.
Sequence search is useful when edit operations & local matches hold more meaning than a dense embedding's geometry.
Protein alignments & containments keep a sketch in front of every sequence, `sketch_bytes` long, 512 unless the index names another multiple of four.
Builds link the graph by the sketches, & every search walks twice: first by the sketches, then by the exact score from the nearest nodes that walk found, as many as a neighbor list holds.

## Geospatial Modality

> [!WARNING]
> Experimental: every binding & NVIDIA and AMD GPUs serve it today, while its interfaces, the default binaries' contents & its relations may still change.

Every entry is one observation: where a device was, how sure it was, which way it looked, how far it saw, & when, like a photo, a video frame or a sensor fix.
The native index converts WGS-84 coordinates into Earth-Centered, Earth-Fixed positions stored as three centimeter-scale `i32` coordinates, 12 of the __32 bytes per observation__, quantizing the rest so that every rounding only widens a test.
Multiple observations can share one key to represent a camera's frames, a vehicle's fixes, or geographic sets.
Every ordering & score is the straight-line chord in meters, which ranks like the great-circle arc on a sphere & reads 1 mm short of the surface geodesic at 10 km; callers wanting geodesics compute them for the reported matches.
One walk around each query position answers four relations: `near` widens the radius by both positions' uncertainty, `visible` adds a clear line of sight over the index's terrain, `sees` asks which cameras see a place, & `seen` what a camera sees.

## Integrations

USearch is used in databases, frameworks & applications:

- [x] ClickHouse: [C++](https://github.com/ClickHouse/ClickHouse/pull/53447), [docs][clickhouse-docs].
- [x] DuckDB: [post][duckdb-docs].
- [x] YugabyteDB: [C++][yugabyte-code], [architecture](https://www.yugabyte.com/blog/yugabytedb-vector-indexing-architecture/), [1B-vector benchmark](https://www.yugabyte.com/blog/benchmarking-1-billion-vectors-in-yugabytedb/).
- [x] ScyllaDB: [Rust](https://github.com/scylladb/vector-store), [presentation](https://www.slideshare.net/slideshow/vector-search-with-scylladb-by-szymon-wasik/276571548).
- [x] TiDB & TiFlash: [C++](https://github.com/pingcap/tiflash), [announcement](https://www.pingcap.com/article/introduce-vector-search-indexes-in-tidb/).
- [x] MemGraph: [C++](https://github.com/memgraph/memgraph/blob/784dd8520f65050d033aea8b29446e84e487d091/src/storage/v2/indices/vector_index.cpp), [announcement](https://memgraph.com/blog/simplify-data-retrieval-memgraph-vector-search).
- [x] Google: [Perch](https://github.com/google-research/perch-hoplite) bioacoustics DB, [UniSim](https://github.com/google/unisim), [RetSim](https://arxiv.org/abs/2311.17264) paper.
- [x] LangChain: [Python](https://github.com/langchain-ai/langchain/releases/tag/v0.0.257) & [JavaScript](https://github.com/langchain-ai/langchainjs/releases/tag/0.0.125).
- [x] Microsoft: [Semantic Kernel](https://github.com/microsoft/semantic-kernel/releases/tag/python-0.3.9.dev) & [vcpkg](https://github.com/microsoft/vcpkg/tree/master/ports/usearch).
- [x] GPTCache: [Python](https://github.com/zilliztech/GPTCache/releases/tag/0.1.29).
- [x] Hugging Face: Sentence-Transformers [docs](https://www.sbert.net/docs/package_reference/quantization.html#sentence_transformers.quantization.semantic_search_usearch), [quantization benchmarks](https://huggingface.co/blog/embedding-quantization).
- [x] MemMachine: [Python](https://github.com/MemMachine/MemMachine/blob/main/packages/server/src/memmachine_server/common/vector_store/vector_search_engine/usearch_engine.py).
- [x] Pathway: [Rust](https://github.com/pathwaycom/pathway).
- [x] Vald: [GoLang](https://github.com/vdaas/vald).
- [x] MatrixOne: [GoLang](https://github.com/matrixorigin/matrixone).
- [x] KurrentDB: [C#](https://github.com/kurrent-io/KurrentDB/blob/master/src/KurrentDB.Kontext/Indexing/USearch/USearchVectorStore.cs), [credits](https://github.com/kurrent-io/KurrentDB/blob/master/NOTICE.md).
- [x] Chroma: [Rust](https://github.com/chroma-core/chroma/blob/main/rust/index/src/usearch.rs), behind their RaBitQ-quantized SPANN index.
- [x] Arm MCP: [Python](https://github.com/arm/mcp/blob/main/arm_kb_search/loaders.py).
- [x] GPT4All: [C++](https://github.com/nomic-ai/gpt4all/blob/main/gpt4all-chat/src/database.cpp).
- [x] Ente: [Rust](https://github.com/ente/ente/blob/main/rust/crates/ml/src/vector_db.rs), [post](https://ente.com/blog/vector-db/).
- [x] Tracy profiler: [C++](https://github.com/wolfpld/tracy/blob/master/profiler/src/profiler/TracyLlmEmbeddings.cpp), behind the embeddings index of its LLM assistant.
- [x] Copilot for Xcode by Intitni: [Swift](https://github.com/intitni/CopilotForXcode/blob/main/Tool/Sources/USearchIndex/UsearchIndex.swift).
- [x] LLM for Unity: [C#](https://github.com/undreamai/LLMUnity/tree/main/Runtime/RAG/usearch), [docs](https://undream.ai/LLMUnity/).
- [x] Music Assistant: [Python](https://github.com/music-assistant/server/blob/dev/music_assistant/providers/sonic_similarity/vectors.py), [docs](https://www.music-assistant.io/plugins/sonic-similarity/).

USearch builds on sibling libraries: [NumKong][numkong] supplies every dense kernel, [StringZilla][stringzilla] the sequence kernels, & [ForkUnion][forkunion] the thread pools behind RAM & NVMe executors.
[UStore](https://github.com/unum-cloud/UStore) pairing documents with their vectors, so both become visible in one transaction, is planned.

Related applications include [SwiftSemanticSearch](https://github.com/ashvardanian/SwiftSemanticSearch) for multimodal retrieval & [USearch Molecules](https://github.com/unum-science/USearchMolecules), indexing 7 billion molecules through 28 billion fingerprints.

## Build Variants

USearch grows with the parts you pull in, & every part left out is refused at runtime rather than failing to link: a member or an engine with `usearch_status_unsupported_k`, a GPU the build holds no kernels for with `usearch_status_device_k`.

- __One header target.__
  `usearch::header` is the in-RAM basic graph index & the utilities under it, ten headers over any metric you write, the standard library & the C types of `usearch::abi`, with nothing to compile.
- __The engine library.__
  `usearch_static` & `usearch_shared` add the C ABI, every residency & the sibling libraries.
  Each numeric type in `USEARCH_DENSE_DTYPES`, & each member of the shape, sequence & geospatial lists, adds kernels for every CPU & GPU class built.
- __GPUs.__
  `USEARCH_CUDA_ARCH`, `USEARCH_ROCM_ARCH` & `USEARCH_METAL_ARCH` embed device kernels & load the vendor runtime only when a device is used, growing the binary & the compile time but adding no runtime dependency.
- __Storage.__
  io_uring, Linux AIO, Windows IoRing & GPUDirect Storage need no switch, while `USEARCH_WITH_LINUX_SPDK` links external SPDK & DPDK archives & needs huge pages at runtime.

### Multiversioned and Monoversioned Builds

USearch compiles in one of two shapes, picked by `USEARCH_MULTIVERSIONED`.

- __Multiversioned builds are for distribution.__
  One binary runs well across diverse machines, because each CPU and each GPU picks its own class at runtime.
  This is the default, and the shape of the Python wheels, the Rust crate and the JavaScript, Swift, Go, Java and C# packages.
- __Monoversioned builds are for throughput.__
  For common hardware and data-center deployments, the binary holds only the best code for one machine.
  These are the leanest binaries: they start fast and take little memory and disk.
  Outside that machine they refuse cleanly with `usearch_status_unsupported_k`, never crashing and never falling back to slower code in silence.
- __The switches.__
  `USEARCH_MULTIVERSIONED=OFF` picks the second shape and `USEARCH_MARCH` names its CPU floor.
  The `xeon4_hopper`, `xeon6_blackwell`, `grace_hopper`, `vera_rubin` and `venice_mi450` presets spell whole machines.

A monoversioned build compiles the single `monoversioned` CPU class in place of the ladder of named ones.
It needs no monoversioned GPU class, as a preset's one GPU architecture already matches a named class, and CMake builds only the class units holding code for it.

## Compatibility

Every modality is served in every residency, with the exceptions the notes under the table name.

| Modality        | RAM |    NVMe     | NVIDIA VRAM | AMD VRAM | Apple VRAM |
| :-------------- | :-: | :---------: | :---------: | :------: | :--------: |
| Dense Vectors   | ✅  |     ✅      |     ✅      |    ✅    |     ✅     |
| Sequences       | ✅  | read-only ¹ |     ✅      |    ✅    |     ✅     |
| Shapes          | ✅  | read-only ¹ |     ✅      |    ✅    | f16 only ² |
| Geospatial Sets | ✅  | read-only ¹ |     ✅      |    ✅    |    · ²     |

¹ Sequence, shape & geospatial checkpoints open on NVMe as read-only views, while a dense one loaded there writes new parts as it refines & reshards.

² Apple GPUs refuse geospatial sets & `f32` shapes with `usearch_status_unsupported_k`, as no Metal kernel meets their `f64` & `f32` numerics contract.

Every GPU refuses filtered search, since a host predicate cannot narrow a device walk; Apple GPUs refuse attention.

The [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#residency) lists the verbs each residency serves.

| Modality        | C & C++ | Python | Rust | JavaScript | Go  | Swift | Java | C#  | Zig | Mojo | Wolfram |
| :-------------- | :-----: | :----: | :--: | :--------: | :-: | :---: | :--: | :-: | :-: | :--: | :-----: |
| Dense Vectors   |   ✅    |   ✅   |  ✅  |     ✅     | ✅  |  ✅   |  ✅  | ✅  | ✅  |  ✅  |   ✅    |
| Sequences       |   ✅    |   ✅   |  ✅  |     ✅     | ✅  |  ✅   |  ✅  | ✅  | ✅  |  ✅  |   ✅    |
| Shapes          |   ✅    |   ✅   |  ✅  |     ✅     | ✅  |  ✅   |  ✅  | ✅  | ✅  |  ✅  |   ✅    |
| Geospatial Sets |   ✅    |   ✅   |  ✅  |     ✅     | ✅  |  ✅   |  ✅  | ✅  | ✅  |  ✅  |   ✅    |

Every binding is a thin layer over the same C ABI, so each exposes every modality the C headers declare, & the engine decides what a residency serves.
The C & C++ column covers the C ABI & the C++ wrapper over it in `cpp/`, while Kotlin & Scala consume the Java surface directly & match its column.
The C++ core also exposes lower-level kits & custom folds, & each binding's guide lists what it does not expose.

Default packages compile only the dense defaults, so the sequence, shapes & geospatial members need a build that names them: the `USEARCH_SEQUENCE_METRICS`, `USEARCH_SHAPES_METRICS` & `USEARCH_GEOSPATIAL_RELATIONS` lists, or a preset such as `release`, which inherits `features_full`.
Every binding reports what its library holds through the `*_compiled` queries of the C ABI, & a left-out member answers `usearch_status_unsupported_k`.

## Experimental Parts

Experimental parts work today.
What we reserve is the right to change them before the final release: their ABI, what the default binaries include, the compilation matrix, & the set of metrics & backends.

- __Sequence, Shape & Geospatial indexes.__
  They serve every binding, RAM, read-only NVMe views & GPUs: sequences & shapes on NVIDIA, AMD & Apple, geospatial sets on NVIDIA & AMD.
  The default packages leave them out, & their member lists may still change, while the Dense modality is stable.
- __Declared verbs.__
  Some verbs are declared ahead of their engines & answer `usearch_status_unsupported_k` in every residency today: search streams & geospatial terrains read from a `path`.
  Others wait on one residency, like cursors on GPUs & saving a sequence, shape or geospatial VRAM index to a buffer.

## Repository Layout

The templates, the C ABI over them & each binding over that ABI keep a top-level folder of their own:

```bash
usearch/
├── include/usearch/  the core C++ 23 templates & containers, one folder per layer & modality
│   ├── utilities/    devices, shards, walks, buffers, sorts & the SafeGraphs format
│   ├── basic/        the reference graph index the other three modalities instantiate
│   ├── dense/        dense vectors in RAM, on NVMe & on NVIDIA, AMD & Apple GPUs
│   ├── sequence/     edit distances & alignments over byte strings
│   ├── shapes/       distances between 3D point clouds
│   └── geospatial/   relations between observations on the Earth
├── c/                the C ABI in usearch/*.h, shared by every binding, & its test
├── cpp/              the C++ wrappers of the C ABI in usearch/*.hpp
├── src/              the instantiations, dispatch & per-class units behind the C ABI
├── src_stub/         a brute-force stand-in answering the same verbs
├── tools/            the `usearch` & `usearch-mpi` command-line tools
├── bench/            benchmarks of search, algebra & NVMe reads
├── test/             the C++ suites & the Python suites
├── verification/     Promela & GenMC models of the concurrent protocols
├── docs/             the SafeGraphs format & the Doxygen configuration
├── explorer/         a browser map of an index's neighborhoods
├── python/           the CPython extension
├── rust/             the crate, over `extern "C"` declarations
├── javascript/       the Node-API addon
├── golang/           the Go package, through cgo
├── swift/            the Swift package, through a Clang module map
├── java/             the Java, Kotlin & Scala SDK, through the FFM API
├── csharp/           the .NET package, through `[LibraryImport]` stubs
├── zig/              the Zig SDK, over `extern fn` declarations
├── mojo/             the Mojo package, opening the shared library at runtime
├── wolfram/          the Wolfram Language package, through LibraryLink
├── numkong/          the dense kernels & tensors, as a git submodule
├── stringzilla/      the sequence kernels, as a git submodule
├── forkunion/        the thread pools & memory topology, as a git submodule
└── smashtable/       the row directories of NVMe indexes, as a git submodule
```

Each binding folder holds its package, its suite & its guide, all over the C ABI in `c/usearch/`.
Conventions, hooks & the commit format are described in [`CONTRIBUTING.md`](https://github.com/unum-cloud/USearch/blob/main/CONTRIBUTING.md).

## Citation

If USearch helps your work, please cite it:

```bibtex
@software{Vardanian_USearch,
  author = {Vardanian, Ash},
  title = {{USearch: One Proximity Graph for Search, Sparse Products \& Attention across RAM, VRAM \& NVMe}},
  doi = {10.5281/zenodo.7949415},
  url = {https://github.com/unum-cloud/USearch},
  license = {Apache-2.0}
}
```

## License

Licensed under the Apache License, Version 2.0.
See `LICENSE` for details.
