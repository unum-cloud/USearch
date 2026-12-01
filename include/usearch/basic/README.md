# Baseline Indexes

The readable reference tier: a graph index over arbitrary payloads, scored by any batched metric you write, under keys you choose.
Its RAM tier needs the standard library and the OS headers only, so together with `utilities/` it ships as a standalone header-only library.
The sequence, shapes and geospatial modalities are instantiations of it: `sequence::ram_index` over StringZilla strings, `shapes::ram_index` over NumKong shape packs, and `geospatial::ram_index` over Earth-fixed positions.
Specialized optimizations, like lock-free readers and SIMD kernel kits, belong to the dense family instead.
The [templates guide](../README.md) shows its in-RAM tier in use: metrics, construction, concurrency and serialization.

## Residency

- `ram_index.hpp`: the in-memory index, with the metric contract, the selectors, the codec and the plans the [templates guide](../README.md) describes.
- `nvme_index.hpp`: the read-only index of one saved part on block storage, opened from its `persisted_columns_t` and walked through the same storage engines as the dense tier.
- `nvme_indexes.hpp`: the read-only view of a saved checkpoint, one part per shard; both walk their parts through `nvme_parts_catalog`, a component over spans of the media and parts each owns.
- `vram_nvidia_index.hpp` and `vram_nvidia_index.cuh`: `basic::vram_ragged_graph`, the NVIDIA component every modality's face owns as a member and forwards its verbs to, in plain C++, and the kernel body every modality's kernels run with the kit their ladder picks.
- `vram_amd_index.hpp` and `vram_amd_index.hip`: `basic::vram_amd_ragged_graph`, the AMD twin of the NVIDIA component, over HIP and the wavefront of each AMD class, 64 lanes on CDNA3 and CDNA4 and 32 on CDNA5.
- `vram_apple_index.hpp` and `vram_apple_index.metal`: `basic::vram_apple_graph`, the Apple twin, whose every column is a shared buffer in unified memory and whose kernels compile from embedded MSL at the first `reserve`.
- `vram_nvidia_indexes.hpp`, `vram_amd_indexes.hpp` and `vram_apple_indexes.hpp`: the sharded indexes over each vendor's component, whose shards share one bound, a batch crossing it opening another shard generation on the same devices.
- `vram_index.cuh`: the vendor-neutral device bodies for the walk, the diversity selection, insertion and re-selection, which NVCC and HIP-Clang share.

## Any Format

Basic indexes serialize to any format, not only SafeGraphs.
RAM indexes save and load through the five caller-placed `columns`, whatever file or buffer the caller places them in.
NVMe indexes read any `persisted_columns_t`: keys, values and neighbors, each a `persisted_column_t` of elements and, when its rows are ragged, their `prefix_sums_t`, located by byte ranges on one medium.
SafeGraphs is the format the compiled library ships, and `safegraphs_persisted_part` in `utilities/safegraphs_format.hpp` is the producer bundled for it.
The one requirement for NVMe is that the columns are uncompressed and addressable by row.
Arrow IPC files and raw-drive slots qualify.
Compressed row-group formats like Parquet do not, since every hop of a walk reads a few hundred bytes at an exact offset.

Take a deliberately odd format, `graph.odd`, that no other tool reads.
It opens with a 64-byte header of its own offsets, then stores the neighbor IDs, the keys and the value bytes, in that order.
It narrows both prefix-sum columns from `u64` to `u32`, halving them, since its graphs hold fewer than four billion links and payload bytes.
The RAM index of the [templates guide](../README.md#building--searching) fills the five columns, the tool writes them in its own order, and an NVMe view walks the file knowing only where each column was written:

```cpp
#include <usearch/basic/nvme_index.hpp>

using us::util::dtype_t;
float_vectors_codec_t codec; // the caller's codec, as the templates guide's Saving & Loading describes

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
