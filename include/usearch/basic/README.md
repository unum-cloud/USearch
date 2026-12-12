# Basic Headers

The readable reference tier: a graph index over arbitrary payloads, scored by any batched metric you write, under keys you choose.
Its RAM tier needs the standard library and the C types of `usearch/types.h` only, so with eight `utilities/` headers it ships as a standalone header-only library.
The sequence, shapes and geospatial modalities instantiate it, while lock-free readers and SIMD kernel kits belong to [`dense/`](../dense/README.md).

## Files

Every residency has its own header, and the GPU ones pair a plain C++ face with the kernels its vendor's compiler builds.

- `ram_index.hpp`: the in-memory index, with the metric contract, the selectors, the codec and the plans.
- `ram_indexes.hpp`: many RAM shards viewed as one, so an index grows past one shard's ID space.
- `shard_checkpoints.hpp`: a lone shard's SafeGraphs monolith, or one per shard beside a manifest.
- `nvme_index.hpp`: the read-only index of one saved part on block storage, opened from its `persisted_columns_t`.
- `nvme_indexes.hpp`: the read-only view of a saved checkpoint, one part per shard.
- `vram_nvidia_index.hpp` and `vram_nvidia_index.cuh`: `basic::vram_ragged_graph`, the NVIDIA component every modality's face forwards to, and its kernel body.
- `vram_amd_index.hpp` and `vram_amd_index.hip`: `basic::vram_amd_ragged_graph`, the AMD twin, 64 lanes a wavefront on CDNA3 and CDNA4 and 32 on CDNA5.
- `vram_apple_index.hpp` and `vram_apple_index.metal`: `basic::vram_apple_graph`, the Apple twin over shared buffers in unified memory.
- `vram_nvidia_indexes.hpp`, `vram_amd_indexes.hpp` and `vram_apple_indexes.hpp`: the sharded indexes over each vendor's component.
- `vram_index.cuh`: the vendor-neutral device bodies of the walk, the selection, insertion and re-selection, shared by NVCC and HIP-Clang.

## Writing Metrics

A metric is a builder that scores one round of candidates against one query at a time, so an expensive metric can batch, pack or upload its candidates before scoring them all at once:

- `reset(query)` opens a round for one query; a walk reopens the same query every round, so a metric that prepares its query keeps that work when nothing changed.
- `push(value)` stages one candidate and answers `staged_k`, or `refused_k` once its staging is full, which makes the walk drain before staging more.
- `drain(distances, radius)` scores everything staged, writes the distances in push order, and clears the staging.

A distance within `radius` must be exact, while one above it may be any value above it, so a kernel can stop scoring a candidate the moment it cannot come back under.
Every verb runs with no locks held, so a `drain` may take milliseconds without stalling another thread, and the values a round pushed stay valid until its `drain` returns.
A metric marked `is_transparent` accepts query forms other than the stored value, such as a `std::string_view` for `std::string` payloads.

```cpp
#include <cmath>  // `std::fabs`
#include <span>   // `std::span`
#include <vector> // `std::vector`

#include <usearch/basic/ram_index.hpp>

namespace us = unum::usearch;

/** Manhattan distance over vectors of any length, scored one staged round at a time. */
struct manhattan_metric_t {
    std::vector<float> const* query_ = nullptr;
    std::vector<std::vector<float> const*> staged_;

    void reset(std::vector<float> const& query) noexcept { query_ = &query, staged_.clear(); }
    us::basic::metric_staging_t push(std::vector<float> const& value) noexcept {
        return staged_.push_back(&value), us::basic::metric_staging_t::staged_k;
    }
    void drain(std::span<double> distances, double) noexcept {
        for (std::size_t i = 0; i != staged_.size(); ++i) {
            double sum = 0;
            for (std::size_t j = 0; j != query_->size(); ++j) sum += std::fabs((*query_)[j] - (*staged_[i])[j]);
            distances[i] = sum;
        }
        staged_.clear();
    }
};
```

## Building & Searching

A single `basic::ram_index` is a complete index on its own, needing no SafeGraphs files, no sharded index around it and no UUIDs.
Keys may be any hashable type, node IDs may be 32 or 64 bits wide, and every record keeps its own key.
An index is a template over the payload, the key, the node ID width and the distance type.
It allocates nothing until its first `reserve` or insert, then grows on demand in chunks of node records that never move, so `reserve` is only a hint that covers ahead.
Every record builds its value from the index's allocator by uses-allocator construction, so the values a caller inserts are best built from `index.get_allocator()` too.
Each thread brings its own metric instance and its own traversal context, which holds the walk's scratch, sits on any allocator such as a per-thread arena, and receives the matches:

```cpp
using index_t = us::basic::ram_index<std::vector<float>, us::util::u64_t>;
index_t index;
if (!index.reserve(1000)) return 1;

manhattan_metric_t metric;
index_t::traversal_context_t context {/* seed */ 42};
std::vector<std::vector<float>> values = {{0, 0, 1}, {0, 1, 0}, {1, 0, 0}};
std::vector<us::util::u64_t> keys = {10, 20, 30};
auto const [inserted, insert_status] = index.insert(std::span {values}, std::span<us::util::u64_t const> {keys},
                                                    metric, std::span<us::util::u64_t> {}, context,
                                                    us::basic::keep_diverse_t {16});

std::vector<float> const query = {0, 0, 0.9f};
auto const [found, search_status] = index.search(query, {}, metric, context);
for (std::size_t i = 0; i != found.count; ++i) {
    auto const [key, key_status] = index.key_of(context.results[i].node_id);
    // `context.results[i].distance` is the match's score, ascending.
}
```

- `insert` moves a batch of payloads in under their keys and is all-or-nothing: capacity and scratch for the whole batch are secured before the first value moves.
- `plan_insert` spreads one batch over threads: it claims, covers and dispenses the whole ID range, each thread places a disjoint slice through the plan's own `insert` with a context `reserve_traversal` sized, and `finish` publishes the batch at once.
  Nothing can fail past the dispense, so every position of a plan must be placed, and a refused fan-out places on the calling thread.
- The selector decides which candidates become neighbors, and holds the neighbors-per-node budget: `basic::keep_diverse_t` prunes by diversity, `basic::keep_closest_t` keeps the nearest.
  Both are per-call values, so heuristics and budgets can change between batches.
- `search` leaves its matches in `context.results`, nearest first, and `key_of`, `value_of`, `find` and `count` translate between node IDs and keys.
- A search may score with a different metric than the one the graph was built with, and a `fold` passed to `search` reads every scored round, for walks that reduce to something other than the nearest matches.

The sharded indexes in `ram_indexes.hpp` and the `vram_*_indexes.hpp` files are what the compiled library builds on top.
Only they narrow the choice, to 32-bit shards whose nodes a shard table locates in 8 bytes.

## Concurrent Calls

The leading template parameter of `insert` and `search` is the caller's synchronization contract:

- `concurrent_k`, the default, admits any mix of readers and writers.
- `immutable_k` certifies no live mutators, so searches read neighbor lists without locks.
- `exclusive_k` certifies sole ownership, compiling every lock out for single-threaded builds.

A violated certification answers `contended_k` instead of returning a silently wrong result.
`save`, `load`, `clear` and `health` never run concurrently with inserts, while `reserve` runs at any time.

## Saving & Loading

Payloads are arbitrary objects, so `save` and `load` take a codec that encodes each value into its own slice and back:

- `storage_requirements(value)` sizes one value's slice.
- `save(value, output)` encodes it.
- `load(input, value)` decodes it into a pre-constructed record.

`save` fills five caller-placed columns sized from `columns_extents`, while searches keep running, and `load` reads them back into an empty index, publishing everything at once.

## Any Format

Basic indexes serialize to any format, not only SafeGraphs.
RAM indexes save and load through the five caller-placed `columns`, whatever file or buffer the caller places them in.
NVMe indexes read any `persisted_columns_t`: keys, values and neighbors, each a `persisted_column_t` of elements and, when its rows are ragged, their `prefix_sums_t`, located by byte ranges on one medium.
SafeGraphs is the format the compiled library ships, and `safegraphs_persisted_part` in `utilities/safegraphs_format.hpp` is the producer bundled for it.

Take a deliberately odd format, `graph.odd`, that no other tool reads.
It opens with a 64-byte header of its own offsets, then stores the neighbor IDs, the keys and the value bytes, in that order.
It narrows both prefix-sum columns from `u64` to `u32`, halving them, since its graphs hold fewer than 4 billion links and payload bytes.
The RAM index above fills the five columns, the tool writes them in its own order, and an NVMe view walks the file knowing only where each column was written:

```cpp
#include <usearch/basic/nvme_index.hpp>

using us::util::dtype_t;
float_vectors_codec_t codec; // the caller's codec, as Saving & Loading describes

auto const [extents, extents_status] = index.columns_extents(codec);
std::vector<us::util::u64_t> keys(extents.nodes), neighbor_sums(extents.nodes + 1), value_sums(extents.nodes + 1);
std::vector<us::util::u64_t> neighbor_ids(extents.neighbors);
std::vector<std::byte> values(extents.value_bytes);
if (us::util::failed(index.save({keys, neighbor_sums, neighbor_ids, value_sums, values}, codec))) return 1;
// Write `graph.odd` with any I/O: the header, `neighbor_ids`, `neighbor_sums` cast to `u32`, `keys`,
// `values` and `value_sums` cast to `u32`, noting where each one starts.

using us::util::prefix_sums_t;
std::size_t const sums_bytes = (extents.nodes + 1) * 4;
us::util::persisted_columns_t persisted;
persisted.nodes = extents.nodes;
persisted.neighbors = {.dtype = dtype_t::u64_k,
                       .data = {neighbor_ids_at, neighbor_ids_at + neighbor_ids.size() * 8},
                       .offsets = prefix_sums_t {dtype_t::u32_k, {neighbor_sums_at, neighbor_sums_at + sums_bytes}}};
persisted.keys = {.dtype = dtype_t::u64_k, .data = {keys_at, keys_at + keys.size() * 8}, .row_width = 1, .row_bytes = 8};
persisted.values = {.dtype = dtype_t::u8_k,
                    .data = {values_at, values_at + values.size()},
                    .offsets = prefix_sums_t {dtype_t::u32_k, {value_sums_at, value_sums_at + sums_bytes}}};

us::basic::nvme_index<float_vectors_codec_t, us::util::u64_t, us::util::u64_t> view {
    us::util::forkunion_allocator_t {}};
if (us::util::failed(view.open("graph.odd", persisted))) return 1;
```

The index never learns the format: only where each column starts, how wide its elements are, and how its rows are found.

## Storage

`basic::nvme_index` serves one part from block storage, read-only, through the same storage walk as the dense tier, and `basic::nvme_indexes` serves the SafeGraphs checkpoints a RAM index saved, one part per shard.
A view keeps each part's column offsets and, for every ragged column, an Elias-Fano directory of its row starts at a few bits per row, so every row costs one covering read.
It reaches ForkUnion through `utilities/nvme_device.hpp` and SmashTable for the directories.

- `nvme_index::open(path, columns)` opens one part as its `persisted_columns_t` locates its rows.
- `nvme_indexes::view(path, paths, metric, executor)` opens a monolith or a manifest, building the directories on the executor's threads.
- `search(count, make_metric, query_of, keys, distances, counts, config, executor)` keeps one metric per query slot, built by the caller's factory on the slot's arena, and hands it every fetched value as the codec's `view`, valid until the next fetch.
- `count`, `contains` and `get` scan the key columns, and `get` reads the value rows of the keys it found.

## Refinement

Insertion is online and greedy: each entry commits to its neighbors once, against the graph as it stands, so the first entries chose from a small graph and no insertion revisits them.
`refine` makes every entry findable, solving a different problem: an approximate nearest-neighbor graph over every entry at once, plus the global properties no single walk can see.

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

A round opens with a health check from a root, measuring every entry's component, in-links and depth without a distance.
A heal then links each island it names to the root's component, again without a distance.
The round draws about the square root of the neighborhoods it needs as hubs and streams every stored entry past them once, so each entry joins the neighborhood of its nearest hub.
A neighborhood over its capacity, what one core's cache holds, draws hubs among its own entries and gathers again, so each entry scores about twice that square root rather than a whole pack.
One whose entries all tie, as duplicates do, is cut into pieces by ID.
Each neighborhood is then re-stitched in one core's cache: every entry is scored against every other, and each keeps the diverse links among its own and its nearest neighborhood-mates, leaving the other slots empty.

A closing health check from the same root decides the verdict:

- __Converged__ once a round changes no entry's links.
- __Improved__ while it changes some.
- __Stalled__ when full entries leave no slot to lower anything that stands.
- __Stopped__ when the caller stopped it.

Every residency runs the same round with the same phases, report and verdicts: RAM on the executor's cores, NVIDIA, AMD and Apple GPUs on their devices, and dense NVMe checkpoints one part at a time, in RAM when the part fits or streamed from the drives when it does not.
Like compaction in a database, refinement is optional and never changes what the index contains, only how well it is connected, and it must never lower recall.

## Resharding

`reshard` moves the entries of its sources into its targets and keeps their links, then runs one round on every target that took entries.
That round heals what arrived into the target's graph without a distance and re-stitches the neighborhoods the moved and resident entries share, so no verb walks to find what an entry links to.

- __Gather.__
  Several sources into one target, after which the other sources end empty and stay the caller's to free.
- __Cut.__
  One source into several targets, as graph-local parts, each grown from a seeded root over the links.
- __Recut.__
  One index as its own only source and target, packing small shards into larger ones while each stays under the shard bound.

Shards hold at most about 4 billion entries, so a collection past that size grows by adding shards, and a recut keeps their count low.
NVMe parts are immutable, so a reshard writes new parts beside the manifests and leaves every index serving its own until the manifests are replaced.
Like a refinement, a reshard is watchable, stoppable and resumable: the handler reports and cancels the closing rounds, never a move, and a plan carries a stopped reshard into the next call, which moves what is still pending and continues the rounds.
While the plan lives, every index it names admits no insertion and no save.

## Limits

The basic tier refuses what its residencies cannot honor, rather than emulating it slowly.

- __NVMe is read-only.__
  A view of sequence, shapes or geospatial parts answers `read_only_k` to every mutation, refinement and reshard included.
- __Columns stay addressable.__
  An NVMe view reads uncompressed columns addressable by row, so Arrow IPC files and raw-drive slots qualify, while Parquet does not, as every hop reads a few hundred bytes at an exact offset.
- __No host predicates on GPUs.__
  A device walk cannot call back into the host, so every GPU refuses filtered search with `unsupported_k`.
- __Shards stay 32-bit.__
  The sharded indexes keep 32-bit node IDs, so each shard holds at most about 4 billion entries.
