# Dense Headers

Equal-width vectors, whose Inner-Product, Angular, Euclidean, Hamming and Jaccard measures all derive from one inner product, so pre-computed per-vector norms cut the arithmetic intensity of the composite metrics by 3×.
The RAM residency is the portable default every platform owns, while the VRAM and NVMe siblings stay opt-in through their own headers.

## Files

Every residency keeps its kits in one file and its index in another, since the class units already compile them apart.

- `types.hpp`: the vocabulary the RAM, VRAM and NVMe indexes share, the attend sink concepts included.
- `ram_metric.hpp`: the CPU kits, NumKong kernels chained per capability tier and picked at compile time.
- `ram_index.hpp`: the concurrent in-memory index over those kits, publishing behind a watermark.
- `ram_indexes.hpp`: the sharded index over RAM shards, one per memory domain, merging searches across them.
- `vram_index.hpp`: the host machinery the NVIDIA and AMD indexes share, filling kernel records, claiming and publishing rows.
- `vram_index.cuh`: the vendor-neutral device bodies of the walk, insert and refine, shared by NVCC and HIP-Clang.
- `vram_nvidia_index.hpp`, `vram_nvidia_index.cuh` and `vram_nvidia_metric.cuh`: the NVIDIA index, its kernels and its kits from `ampere` to `blackwellrtx`.
- `vram_amd_index.hpp`, `vram_amd_index.hip` and `vram_amd_metric.hip`: the AMD index, its kernels and its kits from the ROCm floor to `cdna5`.
- `vram_apple_index.hpp`, `vram_apple_index.metal`, `vram_apple_metric.metal` and `vram_apple_shared.hpp`: the Apple index over unified memory.
- `vram_nvidia_indexes.hpp`, `vram_amd_indexes.hpp` and `vram_apple_indexes.hpp`: the sharded indexes over each vendor's devices.
- `nvme_index.hpp`: one SafeGraphs part walked as a pure state machine of reads, submitted by the engines of `utilities/nvme_device.hpp`.
- `nvme_indexes.hpp`: read-only views of the parts a RAM or VRAM index saved, every read verb of `ram_indexes` over them.
- `shard_checkpoints.hpp`: the SafeGraphs save and load plans every sharded index opens over its shards.
- `ram_reshard.hpp`, `vram_nvidia_reshard.hpp`, `vram_amd_reshard.hpp` and `nvme_reshard.hpp`: the freestanding reshard plans, and on NVMe the refine and build plans writing new parts.

## Two Forms

Every core verb has two entry points on every residency, and the caller picks the one its workload asks for.
The latency form walks one query on the caller's own context and writes the caller's spans, so an application's own threads, each with its own context, search one index at once with nothing claimed and no view to build:

```cpp
auto const dispatched = threads.for_threads([&](std::size_t thread) noexcept {
    auto& context = contexts[thread]; // made once per thread, warm after the first call
    us::dense::node_id_t ids[10];
    us::util::distance_t distances[10];
    auto const [found, status] = index.search(query_of(thread), ids, distances, {}, context);
});
if (fu::failed(fu::dispatched_status(dispatched))) return EXIT_FAILURE; // a busy pool runs nothing
```

The batch form takes `rows_view_t` rows of any castable dtype and fills one output matrix per batch, for throughput: a single shard walks them on its context, and a sharded index fans them over its executor.
A GPU's latency form is its correctness path, since one query never fills the device, so it matches the other residencies in shape, not in speed.

## Attending

`attend` walks the query heads of one token over the index's keys and hands the keys it scores to the caller's sink.
It is the one attention verb, and only these headers carry it: neither the C ABI nor an SDK does.
Query head $h$ belongs to query-head group $h \bmod 8$, so up to 8 heads each rank alone, and a group ranks a key by the best of its heads as $1 - \max_h \langle q_h, k\rangle$.
The groups take turns choosing the next key to expand over one visited set, so a region only one head points at is explored as surely as the one the largest dots point at.
Each group keeps an eighth of the expansion, one expansion serves every group holding the key, and each batch reaches the caller with every head's dot.
On a GPU, the register rungs whose slots split into 8 groups rank this way, and the other rungs keep one ranking by the best head.
The softmax, the values and the outputs are the caller's, so any attention variant folds into the same walk.

A sink is a trivially copyable value of at most 64 bytes.
Its `open` answers a token's fold over the scratch `scratch_bytes` asked for, the fold's `absorb` takes every scored batch with each head's dots `[heads, lanes]` apart and answers whether the walk goes on, and `close` ends the token.
On RAM, and on NVMe with its executor in place of the context, those bodies run on the host and meet `a_host_attend_sink`.
An online softmax keeps one running maximum and partition per token and head, as Flash Attention does:

```cpp
struct softmax_fold_t {
    float logit_scale;
    float* maxima;     // this token's heads, from `-INFINITY`
    float* partitions; // this token's heads, from zero

    us::util::walk_demand_t absorb(std::span<us::util::scored_node_t const> scored,
                                   us::nk::matrix_view<float> dots) noexcept {
        for (std::size_t head = 0; head != dots.extent(0); ++head)
            for (std::size_t lane = 0; lane != scored.size(); ++lane) {
                float const logit = logit_scale * dots[head, lane];
                float const maximum = std::fmax(maxima[head], logit);
                partitions[head] = partitions[head] * std::exp(maxima[head] - maximum) + std::exp(logit - maximum);
                maxima[head] = maximum; // and add the value row of `scored[lane].node_id` likewise
            }
        return us::util::walk_demand_t::continue_k;
    }
};
```

On NVIDIA and AMD GPUs the same bodies run on the device and meet `an_attend_sink`, and the caller's own device unit instantiates the attend kernels over its sink through `cuda_instantiate` or `amd_instantiate`, one line per vendor.
Apple GPUs compile their kernels from MSL at run time, so a sink meeting `a_metal_attend_sink` brings its own source in `metal_source_k`.
Every GPU honors a deferred completion and leaves the sink's writes indeterminate until the context drains, while RAM and NVMe finish inline.
An index that holds no rows still opens and closes every token's fold, so a sink's per-token output is always written.
A sink that also answers `u32_t wanted() const noexcept` meets `a_final_ranks_sink` and takes no batch while the walk runs.
Once the walk ends, the keys its query-head groups kept reach the fold nearest first, each once at its nearest group's distance, the first `wanted` of them, a batch at a time with every head's dot.
`wanted` is read on every call, so a caller changes it with no rebuild, and a GPU sink answers it on the device too.
A walk folds at most its breadth: a GPU stops at the expansion, and RAM and NVMe at their groups' shares, rounded up.
RAM and GPUs score the folded keys again for their dots, while NVMe keeps each group's nearest with their dots as it walks, so no row is read twice.

## Sharded Indexes

A `*_index` is a mono-index and a `*_indexes` the sharded index over shards of it, so `ram_indexes.hpp` reads as "many `ram_index` viewed as one".
Every sharded index but the NVMe one owns the shard table of `utilities/ram_shards.hpp`: shards each owning its keys, rotation-balanced routing of new entries, and the commit word a reader spanning the shards snapshots by.
RAM keeps one shard per memory domain, NVIDIA and AMD any number per device with round-robin ingestion, and Apple one, over its one device.
`utilities/vram_shards.hpp` fans one batched read over NVIDIA or AMD shards, merging every shard's rankings on the first shard's stream before the host sleeps once.
An NVMe view walks every query over all parts on one executor thread, and looks keys up as bulk scans of the key columns.

## Construction

Every residency builds through the same verbs, in this order:

- `insert` wires each node against the graph as it stood, so a narrow `expansion_factor` ingests cheaply and leaves picks a wider walk could improve on.
- `refine` runs the rounds the [basic guide](../basic/README.md#refinement) describes, claims no identity and moves no watermark, so a stopped round merely leaves the graph less improved.
  Call it until a round answers other than improved.
- `reshard` moves entries with their links from its sources into its targets, then runs the same rounds.

`health` is the read-only check a round starts from, reporting the reachable population, its depths, islands and components, with no edit.
Every sharded index and residency reports one `util::refine_report_t`, whose counts and verdicts mean the same everywhere, and fans its rounds over one executor, each shard's on its own device in VRAM.
The RAM mono-index hands out plans instead, since one index knows nothing about pools: `plan_refine` and `plan_health` cut each phase into tasks any number of threads may run, with `advance` the one barrier between phases.

## Limits

The dense tier keeps its geometry fixed and its residencies honest about what they cannot do.

- __Geometry freezes at open.__
  Dimensions, metric and stored scalar are fixed when an index is created or loaded, while its population grows.
- __NVMe writes new parts.__
  A view answers `read_only_k` to inserts, while refine, reshard and build plans write new parts beside the old ones.
- __No host predicates on GPUs.__
  A device walk cannot call back into the host, so every GPU refuses filtered search with `unsupported_k`.
- __Attention walks by dot.__
  `attend` refuses an index that does not walk by dot, heads of another width, no heads, or a scan.
