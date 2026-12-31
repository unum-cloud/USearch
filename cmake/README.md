# Build Controls

Every CMake switch, target and preset of USearch, for packagers vendoring it and contributors building it.
A build grows with the parts it names, and every part left out is refused at runtime rather than failing to link: a member or an engine with `usearch_status_unsupported_k`, a GPU the build holds no kernels for with `usearch_status_device_k`.

## Targets

The C ABI, the libraries behind it and the engine's templates are separate targets, so a consumer links only the layer it calls.

- `usearch::abi` is the C headers of `c/usearch/*.h` alone, with nothing to link.
- `usearch::static` is the archive of the C ABI, holding every residency, the yyjson and ForkUnion objects, and NumKong's kernels inlined, so a binding links one library.
- `usearch::shared` is the same objects as a shared library exporting only the `usearch_*` entry points, and WASI builds the archive alone.
- `usearch::cpp` is the header-only C++ SDK of `cpp/usearch/*.hpp` over `usearch::abi` and `usearch::static`, and sees no engine header.
- `usearch::header` is the whole `include/usearch/` tree as a header-only engine, linking `usearch::abi` and the header targets of NumKong, StringZilla, ForkUnion, SmashTable and yyjson.
  It defines `USEARCH_HEADER_ONLY=1`, which the C++ SDK refuses, and the [templates guide](../include/usearch/README.md) describes it.

Both libraries build only for the targets that link them, unless `USEARCH_BUILD_LIBRARIES=ON` puts them in the default build and the install.
`USEARCH_BUILD_STUB=ON` points `usearch::static` at a brute-force stand-in from `src_stub/`, which answers the same verbs without the engine.

## Library Contents

Five lists decide which members the libraries, tests and benchmarks compile, and the C ABI refuses the rest with `usearch_status_unsupported_k`.
An empty list leaves the whole modality out.

| List                           | Default             | Members                                                |
| :----------------------------- | :------------------ | :----------------------------------------------------- |
| `USEARCH_DENSE_DTYPES`         | `bf16;u1x8;i8;e4m3` | The default 4 & 7 more ¹                               |
| `USEARCH_SHAPES_DTYPES`        | `f16;f32`           | `f16`, `f32`                                           |
| `USEARCH_SHAPES_METRICS`       | empty               | `chamfer`, `hausdorff` & 5 more ²                      |
| `USEARCH_SEQUENCE_METRICS`     | empty               | `protein-alignment`, `dna-overlap`, `utf8-containment` |
| `USEARCH_GEOSPATIAL_RELATIONS` | empty               | `near`, `visible`, `sees`, `seen` ³                    |

> ¹ `f16`, `u8`, `e5m2`, `i4x2`, `u4x2`, `e3m2`, `e2m3` and `nvfp4`.
> ² `gromov-wasserstein`, `wasserstein-procrustes`, `warping-procrustes`, `protein-superposition` and `rna-superposition`.
> ³ One kit serves all four, so any kept relation compiles the whole modality.

Members are separated by semicolons, and a count, a comma, or an unknown or repeated name stops configure.
Each list is seeded from the environment variable of the same name at the first configure, so `pip`, `cargo` and `cmake-js` builds take them too.
The hidden presets `features_empty`, `features_minimal`, `features_default` and `features_full` spell the four common choices, and `shapes_lean`, `shapes_molecules`, `shapes_biology` and `shapes_design` the common shapes subsets.
At runtime, `usearch_dense_dtypes_compiled` and its siblings in `types.h` report what a library holds.

## GPU Kernels

Three switches embed device kernels, and each loads its vendor runtime only when a device is used, so a GPU build adds binary size and compile time but no runtime dependency.

- `USEARCH_CUDA_ARCH` takes `all`, `native` or one code like `100f`.
  `all` is the release set, `80`, `89` and `120` as PTX and `90a` and `100f` as cubins, and `native` maps each GPU `nvidia-smi` lists to the code its class needs.
  It needs the CUDA Toolkit 13.5 or newer, and nothing links `libcuda` or the CUDA runtime.
- `USEARCH_ROCM_ARCH` takes `all`, `native` or one processor like `gfx942`.
  `all` is `gfx942`, `gfx950`, `gfx1250` and `gfx1251`, and `native` the processors `rocm_agent_enumerator` lists.
- `USEARCH_METAL_ARCH` takes `all` or one family like `apple9`, as Metal compiles its kernels on the device at first use.

Every GPU build compiles its host code with Clang, and ROCm builds with ROCm's own `clang++`.

## CPU Classes

USearch compiles in one of two shapes, picked by `USEARCH_MULTIVERSIONED`.

- __Multiversioned builds are for distribution.__
  One binary runs well across diverse machines, because each CPU and each GPU picks its own class at runtime.
  This is the default, and the shape of the Python wheels, the Rust crate and the JavaScript, Swift, Go, Java and C# packages.
- __Monoversioned builds are for throughput.__
  The binary holds only the best code for one machine, so it starts fast and takes little memory and disk.
  Outside that machine it refuses cleanly with `usearch_status_unsupported_k`, never crashing and never falling back to slower code in silence.

`USEARCH_MULTIVERSIONED=OFF` picks the second shape, and `USEARCH_MARCH` names its CPU floor: an ISA level, `native`, or a CPU like `graniterapids`.
Both are seeded from the environment at the first configure.
A monoversioned build compiles the single `monoversioned` CPU class in place of the ladder of named ones, and needs no monoversioned GPU class, as a preset's one GPU architecture already matches a named class.
The [implementation map](../src/README.md#compilation-units) lists the classes and the units each compiles.

## Optional Builds

Everything beyond the C headers is off by default, so a parent project pays only for what it asks for.

| Switch                    | Builds                                                       |
| :------------------------ | :----------------------------------------------------------- |
| `USEARCH_BUILD_LIBRARIES` | Both C libraries, in the default build and the install       |
| `USEARCH_BUILD_TEST`      | The suites of `test/`, and `c/test.c` beside the libraries   |
| `USEARCH_BUILD_BENCH`     | The benchmarks of `bench/`                                   |
| `USEARCH_BUILD_TOOLS`     | The `usearch` CLI, and `usearch-mpi` where MPI is found      |
| `USEARCH_BUILD_STUB`      | The brute-force stand-in of `src_stub/`                      |
| `USEARCH_BUILD_PYTHON`    | The CPython extension, which `scikit-build-core` switches on |
| `USEARCH_BUILD_NODE`      | The Node addon, which `cmake-js` switches on                 |
| `USEARCH_BUILD_SWIFT`     | The artifact bundle SwiftPM links                            |
| `USEARCH_BUILD_WOLFRAM`   | The native library of the Wolfram Language package           |
| `USEARCH_WITH_LINUX_SPDK` | The SPDK engine, found through `pkg-config` ¹                |
| `USEARCH_WITH_JEMALLOC`   | JeMalloc in this project's own executables                   |

> ¹ It links SPDK and DPDK archives whole and needs huge pages at runtime for PCIe controllers.

`io_uring`, Linux AIO, Windows IoRing and GPUDirect Storage need no switch.
`USEARCH_BUILD_SANITIZERS` takes `off`, `address` or `thread`, `USEARCH_WERROR=ON` turns warnings into errors, and `USEARCH_MAX_ERRORS` caps the diagnostics per unit at 1 by default.

## Installing

`USEARCH_INSTALL` is on when USearch is the top-level project, and installs the C headers, the C++ SDK and, with `USEARCH_BUILD_LIBRARIES`, both libraries under one `sdk` component:

```sh
cmake -B build_release -D USEARCH_BUILD_LIBRARIES=ON
cmake --build build_release --parallel
cmake --install build_release --component sdk
```

A consumer then finds the package, whose major version is the only break the C ABI admits:

```cmake
find_package(usearch CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE usearch::cpp)
```

`USEARCH_INSTALL_HEADER=ON` adds the `include/usearch/` tree and `usearch::header`, which `find_package(usearch CONFIG REQUIRED COMPONENTS header)` asks for, finding the installed siblings it includes.
A `usearch.pc` names the shared library for consumers CMake never reaches, and `cpack --config build_release/CPackConfig.cmake` archives the `sdk` component as one stripped tarball.
The tools install under their own `tools` component.

## Machine Presets

`CMakePresets.json` spells the builds this repository runs.

- `debug`, `check`, `relwithdebinfo`, `release`, `profile`, `asan` and `tsan` build for the host CPU.
- `cuda`, `cuda_release`, `rocm`, `rocm_release` and `metal` add one GPU vendor, and `linux_cuda_rocm` both.
- `library` builds the C library alone for packaging, and `swift` the artifact SwiftPM links.
- `linux_arm64`, `linux_riscv64`, `linux_ppc64le`, `linux_loongarch64` and `linux_armv7` cross-compile and test under QEMU, through the toolchain files beside this README.
  `linux_riscv64` compiles through GCC and `linux_riscv64_llvm` through Clang and LLD, with the same QEMU runner.
- `android_arm64`, `android_armv7`, the `wasm32_*` and `wasm64_*` presets and the `msvc2026_*` presets cover the remaining platforms.
- `xeon4_hopper`, `xeon6_blackwell`, `grace_hopper`, `vera_rubin` and `venice_mi450` are monoversioned builds of whole machines.

`FETCHCONTENT_SOURCE_DIR_NUMKONG` and its StringZilla, ForkUnion and SmashTable siblings point a build at local checkouts in place of the pinned commits.

## Binding Builds

Every binding builds the same CMake tree rather than describing a second build of its own.

- __Python.__
  `scikit-build-core` builds `usearch_python` with `USEARCH_BUILD_PYTHON=ON`, so `pip install .` honors the environment variables above.
- __Rust.__
  `build.rs` builds `usearch_static` through CMake; the `cuda` feature sets `USEARCH_CUDA_ARCH`, `all` by default, and the `stub` feature builds the stand-in.
  `USEARCH_LIBRARY_DIR` names an archive already built, and `WASI_SDK_PATH` the SDK of a WASI target.
- __JavaScript.__
  `npm run build-native` runs `cmake-js` with `USEARCH_BUILD_NODE=ON`.
- __Java.__
  Gradle configures with `USEARCH_BUILD_LIBRARIES=1` and builds `usearch_shared`, staging one copy per platform in the JAR.
- __Swift.__
  The `swift` preset writes the artifact, and `USEARCH_SWIFT_ARTIFACT` points `Package.swift` at it.
- __Go.__
  `cgo` links `usearch_static` from the library path.
