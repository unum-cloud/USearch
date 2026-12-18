<h1 align="center">USearch</h1>
<h3 align="center">
One Proximity Graph for Search &amp; Sparse Products<br/>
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
x86 • Arm • RISC-V • POWER • WebAssembly • CUDA • ROCm • Metal
</p>

---

USearch is an open-source proximity-graph index for nearest-neighbor search over dense vectors, sequences, shapes & geospatial sets.
The same graph doubles as a sparse operand, folding sparse matrix products, MaxSim scoring & softmax attention into its traversal.
One checkpoint opens in RAM, VRAM or on NVMe without being rewritten.

Its core is a set of header-only C++23 templates, whose in-RAM basic tier needs only the standard library, a commitment to lightweight systems.
[ClickHouse][clickhouse-code], [DuckDB][duckdb-docs], [ScyllaDB](https://github.com/scylladb/vector-store) and [YugabyteDB][yugabyte-code] embed it for vector search, along with [other databases and AI products](#integrations).

- ✔ __1 Vector Index, 3 Goals:__ search, sparse algebra & attention over one graph.
- ✔ __Many Modalities:__ vectors, strings, shapes & more, behind the same verbs.
- ✔ __3 Residencies:__ RAM, VRAM & NVMe, sharing portable [SafeGraphs](https://github.com/unum-cloud/USearch/blob/main/docs/format.md) files.
- ✔ __128-bit Keys:__ built around UUIDs for large-scale systems.
- ✔ __Concurrent Mutability:__ queries overlap insertions & refinement in RAM.
- ✔ __Verified Consistency:__ searches see whole batches behind a watermark, model-checked.
- ✔ __10+ SDKs:__ from IoT & mobile to GPU neoclouds, over one C ABI.

One of the most important features of USearch is using the hardware your machine already has, but most software leaves idle.
Even SIMD, the most vanilla of those features, often means multiplying dense `f32` vectors with AVX2.
For USearch, it meant developing one of the largest collections of mixed-precision numerical kernels and algebraic transforms in [NumKong][numkong]: `i8` dot-products with `i32` accumulation, packed single-bit arithmetic and FP8 computations on CPUs that have no native FP8 instructions.
In slightly more detail:

- ✔ __SIMD:__ AVX2, WASM v128, LASX, AVX-512, NEON, RVV, Power VSX, Intel AMX, Arm SME and Power MMA across NumKong's kernel collection.
- ✔ __Extended Atomics:__ beyond the standard libraries of C++, Rust or Zig, with [verification models](https://github.com/unum-cloud/USearch/blob/main/verification/README.md) for the index's concurrent protocols.
- ✔ __GPGPU:__ generation-specific kits for NVIDIA Ampere, Ada, Hopper, Blackwell and Blackwell RTX, AMD CDNA 3-5 through ROCm, and Apple GPUs through Metal, with GPUDirect Storage between NVMe drives and GPU memory.
- ✔ __I/O Mechanisms:__ blocking POSIX reads, Windows overlapped I/O, Linux AIO, `io_uring` and SPDK in the storage engines.
- ✔ __Memory Pinning:__ explicit NUMA placement for shards and workers, since linking a different allocator doesn't place the graph near the threads walking it.

That barely begins to describe how many flavors of AVX-512 USearch distinguishes and dispatches under the hood.
The [templates guide](https://github.com/unum-cloud/USearch/blob/main/include/usearch/README.md) goes deeper into the kits, residency layers and core components you can use beyond the default public API.
The [verification notes](https://github.com/unum-cloud/USearch/blob/main/verification/README.md) cover the ordering and publication rules that a language's memory-safety guarantees alone cannot establish.

[clickhouse-code]: https://github.com/ClickHouse/ClickHouse/pull/53447
[duckdb-docs]: https://duckdb.org/2024/05/03/vector-similarity-search-vss.html
[yugabyte-code]: https://github.com/yugabyte/yugabyte-db/blob/366b9f5e3c4df3a1a17d553db41d6dc50146f488/src/yb/vector_index/usearch_wrapper.cc
[numkong]: https://github.com/ashvardanian/NumKong
[stringzilla]: https://github.com/ashvardanian/StringZilla
[forkunion]: https://github.com/ashvardanian/ForkUnion

## Quickstart

The example below is in Python, whose wheels on PyPI cover Linux, macOS and Windows on x86 and Arm:

```sh
pip install usearch
```

Index 10,000 vectors, then search the first 100 of them on an executor, into memory the results own:

```python
import numpy as np
import usearch
from usearch import DenseIndex, DenseMetric, Scalar

index = DenseIndex.init_ram(
    dimensions=256,              # Scalars per vector
    metric=DenseMetric.ANGULAR,  # INNER, ANGULAR, EUCLIDEAN, HAMMING or JACCARD
    quantization=Scalar.BF16,    # The stored scalar type: BF16...E2M3, I8, U8, U1X8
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

Most calls name an Index, an Executor for scheduling, and an Arena for outputs whose size grows with the input.
Typed buffers cross the ABI directly, and arenas own the returned buffers and can be reused once their results are consumed.
Every binding's guide opens with its own Quickstart: [C](https://github.com/unum-cloud/USearch/blob/main/c/README.md#quickstart), [C++](https://github.com/unum-cloud/USearch/blob/main/cpp/README.md#quickstart), [Python](https://github.com/unum-cloud/USearch/blob/main/python/README.md#quickstart), [Rust](https://github.com/unum-cloud/USearch/blob/main/rust/README.md#quickstart), [JavaScript](https://github.com/unum-cloud/USearch/blob/main/javascript/README.md#quickstart), [Go](https://github.com/unum-cloud/USearch/blob/main/golang/README.md#quickstart), [Swift](https://github.com/unum-cloud/USearch/blob/main/swift/README.md#quickstart), [Java](https://github.com/unum-cloud/USearch/blob/main/java/README.md#quickstart), [C#](https://github.com/unum-cloud/USearch/blob/main/csharp/README.md#quickstart), [Zig](https://github.com/unum-cloud/USearch/blob/main/zig/README.md#quickstart), [Mojo](https://github.com/unum-cloud/USearch/blob/main/mojo/README.md#quickstart) and [Wolfram](https://github.com/unum-cloud/USearch/blob/main/wolfram/README.md#quickstart).

## Performance

These are guidance numbers for rough expectations, not percent-accurate measurements.
[RetriEval](https://github.com/ashvardanian/RetriEval) reproduces every row through one harness at matched recall.

| SIFT 1B, `u8`, Euclidean, 10 neighbors | GPU&nbsp;build | GPU&nbsp;search | CPU&nbsp;build | CPU&nbsp;search | Recall@10 |
| :------------------------------------- | -------------: | --------------: | -------------: | --------------: | --------: |
| USearch                                |              - |               - |              - |               - |         - |
| FAISS ¹                                |              - |               - |              - |               - |         - |

> Measured on 1 NVIDIA B300 and 192 cores of AWS Graviton 5.
> ¹ FAISS runs on BLAS on the CPU and on cuVS on the GPU.

The [benchmark tables](https://github.com/unum-cloud/USearch/blob/main/bench/README.md#1b) keep every machine's rows with their expansions.

## Architecture

An index dispatches on its modality, residency, stored scalar type, metric and available hardware.
The build selects the kernel families it includes, and runtime detection picks the newest CPU, GPU and NVMe classes the machine admits, unless the caller pins one.
A description reports the classes an index dispatches as and the `shards_count` it spans.
The graph and its traversal are templated on those kits, so a walk inlines the matching vector loads, dot-products, norms, atomics and wait instructions together.

### Residency

__RAM__ shards follow memory domains, __VRAM__ shards follow devices, and __NVMe__ views follow checkpoint parts.
Sharding partitions the indexed entries rather than replicating the entire graph.
[SafeGraphs](https://github.com/unum-cloud/USearch/blob/main/docs/format.md) holds the keys, vectors, norms and links between those layers.

The useful unit of parallelism changes with residency.
CPU workers overlap independent walks, GPU warps cooperate on their candidates and vector fragments, and NVMe workers keep many pending walks alive while reads complete.
Blackwell kits score candidate batches in `mma.sync` tiles fed by 256-bit loads, while storage walks explicitly yield the reads they need next.
`io_uring` submits those reads through kernel-managed rings, and SPDK uses user-space storage drivers and polling.
The traversal's latency hiding depends on keeping useful work ready between memory accesses, device instructions or I/O completions.

`search_if` makes sense in RAM and on NVMe, because a host predicate can admit results while excluded entries still route the walk.
An arbitrary host callback cannot run inside a device-resident GPU traversal.
`insert` grows RAM and VRAM indexes, while NVMe views serve immutable parts, with separate build and refinement operations writing new parts.
See the [templates guide](https://github.com/unum-cloud/USearch/blob/main/include/usearch/README.md) for the layers and the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#residency) for the verbs served by each residency.

### Modalities

A modality decides what an entry is and how two entries compare, while the graph, its residencies and its verbs stay shared.

| Modality            | Inputs                         | Similarities & Distances           | Status           |
| :------------------ | :----------------------------- | :--------------------------------- | :--------------- |
| __Dense Vectors__   | Equal-width rows or bit sets ¹ | Inner-Product, Angular & 3 more ²  | RAM, VRAM & NVMe |
| __Sequences__       | Byte strings & UTF-8 text      | Alignment, containment & overlap ³ | Preview ⁴        |
| __Shapes__          | 3D point clouds of any size    | Chamfer, Hausdorff & 5 more ⁵      | Preview ⁴        |
| __Geospatial Sets__ | Observations ⁶                 | Near, visible, sees & seen         | Preview ⁷        |

> ¹ Numeric rows of one width, or packed bit sets.
> ² Euclidean, Hamming & Jaccard.
> ³ Global alignment, window containment & shifted overlap.
> ⁴ In every binding, on NVIDIA, AMD & Apple GPUs too.
> ⁵ Wasserstein-Procrustes, Gromov-Wasserstein, Warping-Procrustes, and protein & RNA backbone superposition.
> ⁶ Positions, view cones & time.
> ⁷ In every binding, on NVIDIA & AMD GPUs too.

### Building Indexes

Indexes are built in two very different regimes, and USearch keeps them as separate operations.
`insert` is online and greedy: each entry commits to its neighbors once, against the graph as it stands, and becomes searchable as soon as its batch publishes.
`refine` is macro-level: it heals the islands no search reaches, streams every entry past drawn hubs into neighborhoods, and re-stitches each neighborhood in one core's cache, until a round changes nothing.
`reshard` moves entries between shards with their links, so no verb walks to find what an entry links to.
Like compaction in a database, refinement is optional and never changes what the index contains, and the [basic guide](https://github.com/unum-cloud/USearch/blob/main/include/usearch/basic/README.md#refinement) describes a round phase by phase.

## Dense Modality

Each shard supports up to roughly __4 billion entries__ through 32-bit internal node IDs.
Public keys remain 128-bit UUIDs, and adjacency lists store those compact node IDs rather than repeating UUIDs on every edge.
Several shards extend the collection beyond one shard's address space: `shard_capacity` bounds each, and a full generation of shards opens a new one on the same memory domains or devices.

`USEARCH_DENSE_DTYPES` lists the storage types a build compiles, and the rest answer `usearch_status_unsupported_k`.
The default 4 are `bf16`, `u1x8`, `i8` and `e4m3`, and the full 12 add `f16`, `u8`, `e5m2`, `i4x2`, `u4x2`, `e3m2`, `e2m3` and `nvfp4`.
Inputs can arrive as `f32` or `f64` and convert on ingestion.
Bit sets suit fingerprints, byte integers suit quantized embeddings, and `e4m3` and `bf16` offer floating-point range at different memory costs.

Most dense measures reuse a dot-product and precomputed norms.
Squared Euclidean distance is $\lVert a\rVert^2 + \lVert b\rVert^2 - 2\langle a,b\rangle$, Angular distance derives from the normalized product, and packed-bit intersections yield Hamming and Jaccard distances.
Geometry freezes when the index opens, while the graph's population grows.
`refine` improves its links and `health` checks reachability, making islands visible in the same reports that measure recall and throughput.

### Search & MaxSim

`search` returns keys and distances from the walk's retained candidates.
`search_if` applies a result-admission predicate without severing the routing paths through rejected nodes.
Expansion controls the candidates, and connectivity controls the adjacency width; neither promises an exact nearest neighbor.

`maxsim` ranks multi-vector documents, with token rows sharing one document key.
For query tokens $q_i$ and document tokens $d_j$, it sums each query token's best similarity: $\sum_i \max_j \langle q_i,d_j\rangle$.
The implementation walks the query rows to nominate documents, sharing the graph machinery with ordinary retrieval, then scores every token row of each nominated document exactly.
Each query lands a ragged run of its best `wanted` documents, or of every scored document when `wanted` is zero.
This avoids flattening a document's token geometry into one pooled vector.

### Sparse Linear Algebra & Flash Attention

Sparsity appears at several levels: fixed patterns in Tensor Cores, routed experts in MoE models, and structured operators in State Space Models.
USearch adds a data-dependent computation mask to an $M \times N \times K$ product: __Dense M, Sparse N, Dense K__.
The $M$ query rows choose a subset of the $N$ indexed rows through the graph, while each chosen product consumes all $K$ stored coordinates.

`multiply` exposes those products as a graph-selected portion of $A B^{\mathsf{T}}$.
It returns every pair scored by the traversal, including candidates the nearest-neighbor walk rejected, subject to an optional output bound.
Products are computed over the stored representation, and unvisited entries remain unknown.
The returned offsets delimit query rows, keys identify the selected indexed rows, and scores contain their dot-products.

Exporting entries is one use of the walk.
A custom C++ fold can accumulate $\sum_{j\in S(q)} \langle q,b_j\rangle v_j$ directly, avoiding the product tape and its key exports.
With $v_j = w_j b_j$, a fixed selected set defines a sparse bilinear operator $B_S^{\mathsf{T}} W B_S$; applying a final vector forms $x^{\mathsf{T}} B_S^{\mathsf{T}} W B_S q$.
When the graph chooses $S(q)$ from the query, the resulting operation is adaptive rather than globally linear.

Flash attention is such a fold over a token's query heads, keeping its softmax online: the C++ templates' [`attend`](https://github.com/unum-cloud/USearch/blob/main/include/usearch/dense/README.md#attending) walks every query-head group's region in a ranking of its own and hands the scored keys, with each head's dot, to the caller's softmax, every batch as the walk scores it or only the walk's nearest once it ends.
Sparsity along $K$ needs a compatible custom metric and representation through the core C++ components, beyond the current dense public API.

## Sequence Modality

A metric names what the sequences are: `protein_alignment` scores global alignments, `dna_overlap` aligns reads sliding over each other on either strand, and `utf8_containment` finds the text holding most of a query's windows, in any case.
Sequence search is useful when edit operations and local matches hold more meaning than a dense embedding's geometry.
Builds link the graph by compact sketches of the sequences, and every search walks twice: first by the sketches, then by the exact score.

> 🚧 Works in every binding and on NVIDIA, AMD & Apple GPUs, but its interfaces may still change.

The [sequence guide](https://github.com/unum-cloud/USearch/blob/main/include/usearch/sequence/README.md) covers the metrics, the sketches and their costs.

## Shapes Modality

Shapes are 3D point clouds of any size: molecules, conformers, binding pockets, protein backbones and scans.
Two entries never need the same point count or a correspondence between points, so a 20-atom ligand scores against a 60-atom one without padding, truncation or an atom mapping.
Every kind is invariant to rotation and translation, and symmetric bit for bit, so one distance can weigh a graph edge.

> 🚧 Works in every binding and on NVIDIA, AMD & Apple GPUs, but its interfaces may still change.

The [shapes guide](https://github.com/unum-cloud/USearch/blob/main/include/usearch/shapes/README.md) covers the seven scoring kinds and moving from overlay screeners.

## Geospatial Modality

Every entry is one observation: where a device was, how sure it was, which way it looked, how far it saw, and when, like a photo, a video frame or a sensor fix.
Positions are three centimeter-scale `i32` Earth-fixed coordinates, 12 of the __32 bytes per observation__, ordered by the straight-line chord in meters.
One walk around each query position answers four relations: `near` widens the radius by both positions' uncertainty, `visible` adds a clear line of sight over the index's terrain, `sees` asks which cameras see a place, and `seen` what a camera sees.

> 🚧 Works in every binding and on NVIDIA & AMD GPUs, but its interfaces may still change.

The [geospatial guide](https://github.com/unum-cloud/USearch/blob/main/include/usearch/geospatial/README.md) covers the observation's fields, the terrain and the graph's shape.

## Integrations

USearch runs inside databases and data systems as well as AI products and applications, embedded through its C++, Python, Rust, Go, Swift and C# interfaces.

| Databases & Data Systems                                                     | AI Products & Applications                                                  |
| :--------------------------------------------------------------------------- | :-------------------------------------------------------------------------- |
| ClickHouse: [C++][clickhouse-code], [docs][clickhouse-docs]                  | Google: [Perch][perch], [UniSim][unisim], [RetSim][retsim]                  |
| DuckDB: [post][duckdb-docs]                                                  | Microsoft: [Semantic Kernel][semantic-kernel], [vcpkg][vcpkg]               |
| YugabyteDB: [C++][yugabyte-code], [design][yb-design], [1B benchmark][yb-1b] | LangChain: [Python][langchain-python], [JavaScript][langchain-js]           |
| ScyllaDB: [Rust][scylla-code], [presentation][scylla-talk]                   | Hugging Face: [Sentence-Transformers][sbert], [benchmarks][hf-quantization] |
| TiDB & TiFlash: [C++][tiflash], [announcement][tidb-post]                    | GPT4All: [C++][gpt4all]                                                     |
| MemGraph: [C++][memgraph-code], [announcement][memgraph-post]                | MemMachine: [Python][memmachine]                                            |
| Chroma: [Rust][chroma]                                                       | Arm MCP: [Python][arm-mcp]                                                  |
| KurrentDB: [C#][kurrentdb], [credits][kurrentdb-credits]                     | Ente: [Rust][ente-code], [post][ente-post]                                  |
| Vald: [Go][vald]                                                             | Tracy profiler: [C++][tracy]                                                |
| MatrixOne: [Go][matrixone]                                                   | Copilot for Xcode: [Swift][copilot-xcode]                                   |
| Pathway: [Rust][pathway]                                                     | LLM for Unity: [C#][llmunity], [docs][llmunity-docs]                        |
| GPTCache: [Python][gptcache]                                                 | Music Assistant: [Python][music-assistant], [docs][music-assistant-docs]    |

USearch builds on sibling libraries: [NumKong][numkong] supplies every dense kernel, [StringZilla][stringzilla] the sequence kernels, and [ForkUnion][forkunion] the thread pools behind RAM and NVMe executors.
Related applications include [SwiftSemanticSearch](https://github.com/ashvardanian/SwiftSemanticSearch) for multimodal retrieval and [USearch Molecules](https://github.com/unum-science/USearchMolecules), indexing 7 billion molecules through 28 billion fingerprints.

[clickhouse-docs]: https://clickhouse.com/docs/en/engines/table-engines/mergetree-family/annindexes
[yb-design]: https://www.yugabyte.com/blog/yugabytedb-vector-indexing-architecture/
[yb-1b]: https://www.yugabyte.com/blog/benchmarking-1-billion-vectors-in-yugabytedb/
[scylla-code]: https://github.com/scylladb/vector-store
[scylla-talk]: https://www.slideshare.net/slideshow/vector-search-with-scylladb-by-szymon-wasik/276571548
[tiflash]: https://github.com/pingcap/tiflash
[tidb-post]: https://www.pingcap.com/article/introduce-vector-search-indexes-in-tidb/
[memgraph-code]: https://github.com/memgraph/memgraph/blob/784dd8520f65050d033aea8b29446e84e487d091/src/storage/v2/indices/vector_index.cpp
[memgraph-post]: https://memgraph.com/blog/simplify-data-retrieval-memgraph-vector-search
[chroma]: https://github.com/chroma-core/chroma/blob/main/rust/index/src/usearch.rs
[kurrentdb]: https://github.com/kurrent-io/KurrentDB/blob/master/src/KurrentDB.Kontext/Indexing/USearch/USearchVectorStore.cs
[kurrentdb-credits]: https://github.com/kurrent-io/KurrentDB/blob/master/NOTICE.md
[vald]: https://github.com/vdaas/vald
[matrixone]: https://github.com/matrixorigin/matrixone
[pathway]: https://github.com/pathwaycom/pathway
[gptcache]: https://github.com/zilliztech/GPTCache/releases/tag/0.1.29
[perch]: https://github.com/google-research/perch-hoplite
[unisim]: https://github.com/google/unisim
[retsim]: https://arxiv.org/abs/2311.17264
[semantic-kernel]: https://github.com/microsoft/semantic-kernel/releases/tag/python-0.3.9.dev
[vcpkg]: https://github.com/microsoft/vcpkg/tree/master/ports/usearch
[langchain-python]: https://github.com/langchain-ai/langchain/releases/tag/v0.0.257
[langchain-js]: https://github.com/langchain-ai/langchainjs/releases/tag/0.0.125
[sbert]: https://www.sbert.net/docs/package_reference/quantization.html#sentence_transformers.quantization.semantic_search_usearch
[hf-quantization]: https://huggingface.co/blog/embedding-quantization
[gpt4all]: https://github.com/nomic-ai/gpt4all/blob/main/gpt4all-chat/src/database.cpp
[memmachine]: https://github.com/MemMachine/MemMachine/blob/main/packages/server/src/memmachine_server/common/vector_store/vector_search_engine/usearch_engine.py
[arm-mcp]: https://github.com/arm/mcp/blob/main/arm_kb_search/loaders.py
[ente-code]: https://github.com/ente/ente/blob/main/rust/crates/ml/src/vector_db.rs
[ente-post]: https://ente.com/blog/vector-db/
[tracy]: https://github.com/wolfpld/tracy/blob/master/profiler/src/profiler/TracyLlmEmbeddings.cpp
[copilot-xcode]: https://github.com/intitni/CopilotForXcode/blob/main/Tool/Sources/USearchIndex/UsearchIndex.swift
[llmunity]: https://github.com/undreamai/LLMUnity/tree/main/Runtime/RAG/usearch
[llmunity-docs]: https://undream.ai/LLMUnity/
[music-assistant]: https://github.com/music-assistant/server/blob/dev/music_assistant/providers/sonic_similarity/vectors.py
[music-assistant-docs]: https://www.music-assistant.io/plugins/sonic-similarity/

## Differences & Limitations

USearch makes opinionated choices: one key type, compact storage and a small set of verbs.

- __One key type:__ every entry sits under a 128-bit UUID, and integer IDs park in its low 8 bytes.
- __No `f32` or `f64` storage:__ dense vectors store from `bf16` down to single bits, and wider rows convert on ingestion.
- __No deletions in the C ABI yet:__ `clear` empties an index, while retiring single entries means rebuilding.

## Compatibility

Every modality is served in every residency, with the exceptions the notes under the table name.

| Modality        | RAM |    NVMe     | NVIDIA VRAM | AMD VRAM |  Apple VRAM  |
| :-------------- | :-: | :---------: | :---------: | :------: | :----------: |
| Dense Vectors   |  ✔  |      ✔      |      ✔      |    ✔     |      ✔       |
| Sequences       |  ✔  | read-only ¹ |      ✔      |    ✔     |      ✔       |
| Shapes          |  ✔  | read-only ¹ |      ✔      |    ✔     | `f16` only ² |
| Geospatial Sets |  ✔  | read-only ¹ |      ✔      |    ✔     |     · ²      |

> ¹ Sequence, shape and geospatial checkpoints open on NVMe as read-only views, while a dense one there writes new parts as it refines and reshards.
> ² Apple GPUs refuse geospatial sets and `f32` shapes with `usearch_status_unsupported_k`, as no Metal kernel meets their `f64` and `f32` numerics contract.

Every GPU refuses filtered search, since a host predicate cannot narrow a device walk, and the [C guide](https://github.com/unum-cloud/USearch/blob/main/c/README.md#residency) lists the verbs each residency serves.
Every binding is a thin layer over the same C ABI, so C, C++, Python, Rust, JavaScript, Go, Swift, Java, Kotlin, Scala, C#, Zig, Mojo and Wolfram all expose every modality the C headers declare.
Default packages compile only the dense defaults, so the sequence, shapes and geospatial members need a build naming them in the `USEARCH_SEQUENCE_METRICS`, `USEARCH_SHAPES_METRICS` and `USEARCH_GEOSPATIAL_RELATIONS` lists, as the [build controls](https://github.com/unum-cloud/USearch/blob/main/cmake/README.md#library-contents) describe.

The headers need a C++23 compiler: GCC 15, Clang 22 with libstdc++ 15 or libc++ 22, Xcode 26 or VS 2026; CUDA code needs nvcc 13.5.
Building from source needs CMake 4.3, or 4.4 with CUDA, which `pip install cmake` provides where the system package is older.

## Build Variants

USearch grows with the parts you pull in, and every part left out is refused at runtime rather than failing to link.
Multiversioned builds pick each CPU and GPU class at runtime for distribution, while monoversioned builds hold only one machine's best code for throughput.
The [build controls](https://github.com/unum-cloud/USearch/blob/main/cmake/README.md) list every target, switch and preset.

## Repository Layout

The templates, the C ABI over them and each binding over that ABI keep a top-level folder of their own:

```bash
usearch/
├── include/usearch/  the core C++23 templates & containers, one folder per layer & modality
│   ├── utilities/    devices, shards, walks, buffers, sorts & the SafeGraphs format
│   ├── basic/        the reference graph index the other three modalities instantiate
│   ├── dense/        dense vectors in RAM, on NVMe & on NVIDIA, AMD & Apple GPUs
│   ├── sequence/     alignments, overlaps & containments over byte strings
│   ├── shapes/       distances between 3D point clouds
│   └── geospatial/   relations between observations on the Earth
├── c/                the C ABI in usearch/*.h, shared by every binding, & its test
├── cpp/              the C++ wrappers of the C ABI in usearch/*.hpp
├── src/              the instantiations, dispatch & per-class units behind the C ABI
├── src_stub/         a brute-force stand-in answering the same verbs
├── cmake/            the build controls, presets & toolchain files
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
  title = {{USearch: One Proximity Graph for Search \& Sparse Products across RAM, VRAM \& NVMe}},
  doi = {10.5281/zenodo.7949415},
  url = {https://github.com/unum-cloud/USearch},
  license = {Apache-2.0}
}
```

## License

Licensed under the Apache License, Version 2.0.
See `LICENSE` for details.
