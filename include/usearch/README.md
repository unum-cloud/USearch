# USearch Templates

`include/usearch/` holds the core C++ 23 templates and containers USearch's engine is built from: graph indexes over any payload, metric and key, the dense kernel kits, and the RAM, VRAM and NVMe residencies of every modality.
They serve advanced users who build their own indexes, metrics or file formats rather than calling the engine.

## Getting Them

`usearch::header` is the whole `include/usearch/` tree as a header-only engine, linking `usearch::abi` and the header targets of NumKong, StringZilla, ForkUnion, SmashTable and yyjson that the tree includes.
Vendoring USearch through `FetchContent` fetches those siblings at the commits USearch pins, and the one target brings them all:

```cmake
FetchContent_Declare(usearch GIT_REPOSITORY https://github.com/unum-cloud/USearch.git GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(usearch)
target_link_libraries(your_target PRIVATE usearch::header)
```

An install carries the tree only when configured with `USEARCH_INSTALL_HEADER=ON`, as the [build controls](../../cmake/README.md#installing) describe.
These headers carry no stability promise: their names, layouts and signatures change with the engine in any release, while the C ABI of `c/usearch/*.h` and the C++ SDK of `cpp/usearch/*.hpp` are versioned.
Pin a commit, not a version, when building on them.

## Layers

The tree stacks in three layers, and each folder opens the namespace `unum::usearch::<folder>`, so every header is spelled `<usearch/<folder>/...>`.

- __Utilities.__
  `utilities/` holds what every index stands on: devices and executors, shard tables, walks, buffers, hash tables, sorts and the SafeGraphs format, under `unum::usearch::utilities`, aliased `util`.
- __Basic.__
  `basic/` is the reference graph index over any payload, metric and key, with its RAM, VRAM and NVMe residencies.
  Its RAM tier, `basic/ram_index.hpp` and `basic/ram_indexes.hpp` with the eight `utilities/` headers under them, needs only the standard library and the C types of `usearch/types.h`.
- __Modalities.__
  `sequence/`, `shapes/` and `geospatial/` instantiate the basic index over their payloads and kits, while `dense/` keeps its own indexes, with lock-free readers and SIMD kernel kits.

A file's prefix names its residency: `ram_`, `nvme_`, `vram_nvidia_`, `vram_amd_` or `vram_apple_`.
A `*_index` is one graph, a `*_indexes` the sharded index viewing many as one, and a `*_metric` the kernel kits of one residency.
The `.hpp` faces stay plain C++, while device code sits in `.cuh` files for NVCC, `.hip` files for HIP-Clang and `.metal` files, which Apple GPUs compile from embedded source at first use.

## Deeper Layers

Each folder's guide covers its files, its concepts and what it refuses.

- [`utilities/`](utilities/README.md): devices, shards, walks, buffers, sorts and the SafeGraphs format every folder stands on.
- [`basic/`](basic/README.md): the reference graph index, writing metrics, building, searching, saving, refining and resharding.
- [`dense/`](dense/README.md): dense vectors, their NumKong kits, the two forms of every verb, sharded indexes and [`attend`](dense/README.md#attending), the attention walk only these headers carry.
- [`sequence/`](sequence/README.md): byte strings, text, DNA and proteins under alignment, overlap and containment.
- [`shapes/`](shapes/README.md): 3D point clouds, their scoring kinds and residencies, and moving from overlay screeners.
- [`geospatial/`](geospatial/README.md): observations on the Earth, and the relations between them.
