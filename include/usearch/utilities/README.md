# Utilities Headers

The vocabulary every index folder stands on: devices and executors, shard tables, walks, buffers, hash tables, sorts and the SafeGraphs format.
It holds no index of its own, so a reader comes here from [`basic/`](../basic/README.md) or [`dense/`](../dense/README.md) to see what their templates are built from.

## Files

Files are named by the residency they serve, `ram_`, `nvme_` or `vram_`, and a vendor where one applies.

- `types.hpp`: statuses, `expected`, scalar aliases and the other types every header shares, under `unum::usearch::utilities`, aliased `util`.
- `sanitizers.hpp`: mutex and container annotations for the thread and address sanitizers, compiling to no-ops elsewhere.
- `ram_buffers.hpp`: flat containers for walks, heaps, sorted and growing buffers, chunked columns and arenas.
- `ram_tables.hpp`: open-addressing hash sets and multimaps for visited nodes and key lookups.
- `ram_sorts.hpp`: orderings that never allocate, sorting networks, an in-place radix grouping and a heap selection.
- `ram_device.hpp`: memory-domain placement, the ForkUnion allocator and the RAM executor.
- `ram_shards.hpp`: the shard table every sharded index owns, its routing rotation and its commit word.
- `ram_walks.hpp`: the breadth-first walk every sharded index's cursor shares.
- `sample.hpp`: the plan behind every residency's `sample` verb, its roots, paths and regions.
- `blocking_files.hpp`: files addressed by offset or mapped as memory, both read through `subspan` and `copy_bytes`.
- `safegraphs_format.hpp`: the SafeGraphs JSON header and manifest, read and written through yyjson.
- `nvme_device.hpp`: the media, the I/O queues that read them and the executor driving one queue per thread.
- `nvme_walks.hpp`: the storage walk every NVMe index drives, one thread's walks as a pure state machine of reads.
- `vram_device.hpp`: the vendor-neutral GPU residency, every vendor's driver, the device listing, one executor and one arena.
- `vram_nvidia_device.hpp` and `vram_nvidia_device.cuh`: one NVIDIA GPU's driver, streams and memory, and its device-side warp policy.
- `vram_amd_device.hpp` and `vram_amd_device.hip`: the AMD twins over the HIP runtime.
- `vram_apple_device.hpp` and `vram_apple_shared.hpp`: one Apple GPU's streams, shared buffers and pipelines, and what its kernels share.
- `vram_queue.cuh` and `vram_queue.metal`: the device-side candidates, frontiers and visited sets of a walk, for CUDA and HIP and for Metal.
- `vram_walks.hpp`: the host half of every vendor's walks, the arena slices and register rungs.
- `vram_shards.hpp`: one batched read fanned over NVIDIA or AMD shards and merged on the first shard's stream.

## Executors

An executor is where a verb runs, and it owns the scratch the verb works through.
`ram_executor` wraps a ForkUnion pool over the memory domains it was spawned on, the NVMe executor opens one I/O queue per thread, and `gpu_executor_t` holds the executor of one GPU vendor, whose streams drive its devices.
Each engine sizes and reuses its scratch, so a warm verb allocates nothing past the outputs its caller asked for.

## Storage Engines

`nvme_device.hpp` reads block storage through one queue type per engine: blocking POSIX reads, Linux AIO, `io_uring` over block nodes or as NVMe passthrough over character nodes, SPDK in user space, and Windows IoRing.
`nvme_walks.hpp` never waits on any of them: a walk yields the reads it needs next and resumes when they complete, so one thread keeps many walks in flight.

## SafeGraphs Format

Every checkpoint the compiled library writes is SafeGraphs: a self-describing JSON header in front of the keys, vectors, norms and neighbor columns of one part, and a JSON manifest beside many parts.
Its headers are read and written positionally through a mapping, a buffer or a file slice, and the [format notes](../../../docs/format.md) describe the layout byte by byte.

## Limits

These headers stay small by refusing the conveniences that cost a hot path.

- __No exceptions.__
  Every fallible call answers a status or an `expected`, so a failed reservation never unwinds a walk.
- __No allocating sorts.__
  `ram_sorts.hpp` replaces every library sort on a hot path.
- __No vendor SDKs.__
  Each vendor's runtime is declared without its SDK and loaded once by the caller, and a vendor whose runtime is absent contributes no devices.
