cmake_minimum_required(VERSION 4.3)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" usearch_version_name_ LIMIT_COUNT 1)
# `project()` takes the numeric core alone, so a candidate's suffix stays in the name.
if (NOT usearch_version_name_ MATCHES "^([0-9]+\\.[0-9]+\\.[0-9]+)")
    message(FATAL_ERROR "VERSION must start with MAJOR.MINOR.PATCH, not '${usearch_version_name_}'")
endif ()
project(
    usearch
    VERSION ${CMAKE_MATCH_1}
    LANGUAGES C CXX
    DESCRIPTION "One Proximity Graph for Search & Sparse Products across RAM, VRAM & NVMe"
    HOMEPAGE_URL "https://www.unum.cloud/docs/usearch"
)

# The floors are the newest GCC and Clang an Ubuntu LTS packages; the Android NDK pins a Clang of its own.
foreach (language_ C CXX)
    set(compiler_ "${CMAKE_${language_}_COMPILER_ID}")
    set(version_ "${CMAKE_${language_}_COMPILER_VERSION}")
    if (compiler_ STREQUAL "GNU" AND version_ VERSION_LESS 15)
        message(FATAL_ERROR "${language_} needs GCC 15 or newer, not ${version_}")
    elseif (compiler_ STREQUAL "Clang" AND NOT ANDROID AND version_ VERSION_LESS 22)
        message(FATAL_ERROR "${language_} needs Clang 22 or newer, not ${version_}")
    elseif (compiler_ STREQUAL "MSVC" AND MSVC_VERSION VERSION_LESS 1950)
        message(FATAL_ERROR "${language_} needs Visual Studio 2026 or newer, not MSVC ${version_}")
    endif ()
endforeach ()

# No target uses C++20 modules, and a Clang installed without `clang-scan-deps` would fail every C++ unit.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# The file runs top to bottom: the options and the settings they validate, the defaults every target is created under,
# the header-only targets, the siblings and the other dependencies, the wiring every compiled target shares, the
# subdirectories, and the install and export rules.

# Options
option(USEARCH_INSTALL "Install the C ABI, the C++ SDK and, with USEARCH_BUILD_LIBRARIES, both libraries"
       ${PROJECT_IS_TOP_LEVEL}
)
option(USEARCH_INSTALL_HEADER "Install include/usearch/ and export usearch::header" OFF)

option(USEARCH_WITH_JEMALLOC "Use JeMalloc for faster memory allocations" OFF)

option(USEARCH_BUILD_TEST "Compile test/, and c/test.c alongside USEARCH_BUILD_LIBRARIES" OFF)
option(USEARCH_BUILD_BENCH "Compile the benchmarks in bench/" OFF)
option(USEARCH_BUILD_LIBRARIES "Build and install the shared and static C 99 libraries by default" OFF)
option(USEARCH_BUILD_STUB "Compile a brute-force stand-in for the C 99 interface" OFF)
option(USEARCH_BUILD_WOLFRAM "Compile a native library for the Wolfram Language bindings" OFF)
option(USEARCH_BUILD_PYTHON "Compile the CPython extension; `scikit-build-core` switches it on" OFF)
option(USEARCH_BUILD_NODE "Compile the Node addon; `cmake-js` switches it on" OFF)
option(USEARCH_BUILD_SWIFT "Package the static library for SwiftPM, as an XCFramework or an artifact bundle" OFF)
option(USEARCH_BUILD_TOOLS "Compile the command-line tools in tools/, and their MPI build where MPI is found" OFF)
set(USEARCH_CUDA_ARCH ""
    CACHE STRING "NVIDIA code the index variants, tests and benchmarks build for: empty, all, native or one like 100f"
)
set(USEARCH_ROCM_ARCH ""
    CACHE STRING "AMD processor the index variants and tests build for: empty, all, native or one like gfx942"
)
set(USEARCH_METAL_ARCH "" CACHE STRING
                                "Apple GPU family the index variants and tests serve: empty, all or one like apple9"
)
option(USEARCH_WITH_LINUX_SPDK "Compile the SPDK engine into every target, finding SPDK through pkg-config" OFF)
option(USEARCH_WERROR "Treat compiler warnings as errors" OFF)
set(USEARCH_BUILD_SANITIZERS "off"
    CACHE STRING "Sanitizers for USearch's own targets: off, address (with leak and undefined) or thread"
)
set_property(CACHE USEARCH_BUILD_SANITIZERS PROPERTY STRINGS off address thread)

# Seeded from the environment at the first configure, so `cargo`, `cmake-js` and `scikit-build-core` honour
# `USEARCH_MARCH=native` and `USEARCH_MULTIVERSIONED=OFF`.
set(USEARCH_MARCH "$ENV{USEARCH_MARCH}"
    CACHE STRING
          "The `-march` floor: empty for the architecture floor, an ISA level, native, or a CPU like graniterapids"
)
set(usearch_multiversioned_ ON)
if (DEFINED ENV{USEARCH_MULTIVERSIONED})
    set(usearch_multiversioned_ "$ENV{USEARCH_MULTIVERSIONED}")
endif ()
option(USEARCH_MULTIVERSIONED "Compile every CPU class above the floor, or one monoversioned class for USEARCH_MARCH"
       ${usearch_multiversioned_}
)

# The library, its tests and benchmarks compile the listed members of each selection, and the C interface refuses the
# rest with `usearch_status_unsupported_k`; an empty list leaves a whole modality out. The defaults cover the common
# embeddings at a fraction of the build, and every package ships them.
include(cmake/usearch_features.cmake)
usearch_members_option(DENSE_DTYPES "bf16;u1x8;i8;e4m3" "Dense storage dtypes to compile")
usearch_members_option(SHAPES_METRICS "" "Shapes metrics to compile, such as chamfer;hausdorff")
usearch_members_option(SHAPES_DTYPES "f16;f32" "Shapes storage widths to compile, such as f16")
usearch_members_option(SEQUENCE_METRICS "" "Sequence metrics to compile, such as utf8-containment;dna-overlap")
usearch_members_option(GEOSPATIAL_RELATIONS "" "Geospatial relations to compile, such as near;visible;sees;seen")
configure_file(cmake/usearch_features.h.in ${PROJECT_BINARY_DIR}/generated/usearch_features.h @ONLY)

# One diagnostic is what an iteration wants; surveying a tree that has drifted wants the whole list at once.
set(USEARCH_MAX_ERRORS "1" CACHE STRING "Diagnostics a compiler emits before giving up on a translation unit")

# Enable the in-repo Git hooks. Git will not auto-run hooks shipped inside a clone (that would let any cloned repo
# execute code), so point `core.hooksPath` at `.githooks` here - configuring the build arms the `pre-commit` checks.
# Skipped when built as a subproject or without `.git` (tarball / export builds).
if (PROJECT_IS_TOP_LEVEL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
    execute_process(
        COMMAND git config core.hooksPath .githooks
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE usearch_hooks_status_
        OUTPUT_QUIET ERROR_QUIET
    )
    # `git clang-format` skips `.hip` and `.metal` unless told, while `pre-commit` judges them.
    execute_process(
        COMMAND git config clangFormat.extensions c,h,cc,cpp,hpp,cu,cuh,hip,metal
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_QUIET ERROR_QUIET
    )
    if (usearch_hooks_status_ EQUAL 0)
        message(STATUS "usearch: Git hooks enabled (core.hooksPath -> .githooks)")
    endif ()
endif ()

# The build type when the caller names none, on generators that take one.
get_property(usearch_multi_config_ GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if (NOT usearch_multi_config_ AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

# Every artifact lands at the top of the build tree, however deep the directory that declares it - one `-L`, one path to
# a binary, no guessing which subdirectory a target chose. Multi-configuration generators would nest a second level,
# `build_debug\Debug` on Windows, so each configuration is pinned to the same place as the default. Set before any
# target exists, since these seed a target's properties at creation.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach (configuration_ DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}")
endforeach ()

# The compiled siblings land as archives inside our shared objects, so every one is position-independent.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# An installed core's imported targets would collide with in-tree ones, so a binding over it builds nothing else.
set(USEARCH_LIBRARY_DIR "" CACHE PATH "The lib/ of an installed portable core, which bindings wrap instead of a build")
if (USEARCH_LIBRARY_DIR)
    find_package(usearch CONFIG REQUIRED PATHS "${USEARCH_LIBRARY_DIR}/cmake/usearch" NO_DEFAULT_PATH)
    if (USEARCH_BUILD_PYTHON)
        add_subdirectory(python)
    endif ()
    if (USEARCH_BUILD_NODE)
        add_subdirectory(javascript)
    endif ()
    return()
endif ()

# The engine of `include/` over the C types of `usearch::abi`, define-free, which every unit compiled here links
# privately, taking the siblings' include directories from `usearch_setup_target`. It carries no compile feature, so the
# pure-C targets keep their standard. `usearch::header` is the same tree as the header-only deployment, with
# `USEARCH_HEADER_ONLY=1`, which the C++ SDK in `cpp/` refuses, and it links the siblings the tree includes.
include(GNUInstallDirs)
add_library(usearch_engine_ INTERFACE)
target_include_directories(usearch_engine_ INTERFACE "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/>")
target_link_libraries(usearch_engine_ INTERFACE usearch_abi)

add_library(usearch_header INTERFACE)
add_library(${PROJECT_NAME}::header ALIAS usearch_header)
set_target_properties(usearch_header PROPERTIES EXPORT_NAME header)
# A media list draws its identity from `BCryptGenRandom` on Windows.
target_link_libraries(
    usearch_header INTERFACE $<BUILD_INTERFACE:usearch_engine_> usearch_abi $<$<PLATFORM_ID:Windows>:bcrypt>
)
target_include_directories(usearch_header INTERFACE "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_definitions(usearch_header INTERFACE USEARCH_HEADER_ONLY=1)
if (CMAKE_SIZEOF_VOID_P EQUAL 4 AND CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
    target_compile_definitions(usearch_engine_ INTERFACE _FILE_OFFSET_BITS=64)
    target_compile_definitions(usearch_header INTERFACE _FILE_OFFSET_BITS=64)
endif ()
target_compile_features(usearch_header INTERFACE cxx_std_23)
# What the tree includes, linked here for the build tree and by the package for the installed one, which cannot name the
# siblings' targets in its export; ForkUnion's archive serves `forkunion.h`.
set(usearch_header_dependencies_ numkong::header stringzilla::header forkunion::header forkunion::cpp
                                 smashtable::header yyjson::yyjson
)
foreach (dependency_ IN LISTS usearch_header_dependencies_)
    target_link_libraries(usearch_header INTERFACE $<BUILD_INTERFACE:${dependency_}>)
endforeach ()
# MSVC reads BOM-less UTF-8 in the system code page, so consumers of these Unicode-commented headers need `/utf-8`.
target_compile_options(
    usearch_header INTERFACE "$<$<OR:$<COMPILE_LANG_AND_ID:C,MSVC>,$<COMPILE_LANG_AND_ID:CXX,MSVC>>:/utf-8>"
)

# Dependencies: the siblings through `usearch_sibling`, the rest each acquired by its own `cmake/<dependency>.cmake`,
# and each only for the builds that compile against it.
include(FetchContent)

if (APPLE)
    set(CMAKE_THREAD_LIBS_INIT "-lpthread")
    set(CMAKE_HAVE_THREADS_LIBRARY 1)
    set(CMAKE_USE_WIN32_THREADS_INIT 0)
    set(CMAKE_USE_PTHREADS_INIT 1)
    set(THREADS_PREFER_PTHREAD_FLAG ON)
endif ()
find_package(Threads REQUIRED)

include(cmake/usearch_flags.cmake)
# NVCC hosts on CUDAHOSTCXX, else on a cached host, else on the C++ compiler, the order CMake's CUDA detection reads,
# for NumKong's CUDA units fetched next and USearch's own alike.
if (USEARCH_CUDA_ARCH)
    if (NOT "$ENV{CUDAHOSTCXX}" STREQUAL "")
        set(CMAKE_CUDA_HOST_COMPILER "$ENV{CUDAHOSTCXX}")
    elseif (NOT CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    endif ()
endif ()
include(cmake/usearch_siblings.cmake)
# The floor lands after the siblings, so MSVC's `native` reads which capabilities NumKong found this host runs. Each
# class unit picks its own floor and the host-tuned suites override it, so every target applies the floor itself.
set(usearch_native_probe_library_ numkong)
set(usearch_native_probe_capabilities_ diamond skylake haswell neonbfdot neonsdot neonhalf)
set(usearch_arch_per_target_ ON)
include(cmake/usearch_platform.cmake)
# Only `safegraphs_format.hpp` reaches for yyjson, which the compiled targets link and `usearch::header` names.
include(cmake/yyjson.cmake)
if (USEARCH_BUILD_TEST
    OR USEARCH_BUILD_BENCH
    OR USEARCH_BUILD_TOOLS
    OR USEARCH_BUILD_STUB
)
    include(cmake/fmt.cmake)
endif ()
if (USEARCH_WITH_JEMALLOC)
    include(cmake/jemalloc.cmake)
endif ()
if (USEARCH_WITH_LINUX_SPDK)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(usearch_spdk REQUIRED spdk_nvme spdk_env_dpdk)
    pkg_check_modules(usearch_spdk_system REQUIRED spdk_syslibs)
endif ()

include(cmake/usearch_gpu.cmake)

# Shared wiring for every target this project builds. Optimization and debug level are deliberately absent: they live in
# `CMAKE_<LANG>_FLAGS_<CONFIG>`, where a preset or a command-line switch can move them. Only what the code actually
# depends on - fast math, the diagnostics, the sanitizers - is pinned here, and only for the host languages, so a unit
# the CUDA driver compiles is not handed flags it rejects. `HOST` tunes for the machine at hand and takes no probe
# verdict, since the compiler's own feature macros then say exactly what the host has. `SDK` links NumKong's C++ SDK over
# its library in place of the inlined kernels, for a unit that calls NumKong's verbs and instantiates no kit.
function (usearch_setup_target target_)
    cmake_parse_arguments(PARSE_ARGV 1 arg "HOST;SDK" "" "")
    # Compiler-specific options List of all possible compiler IDs:
    # https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_COMPILER_ID.html
    if (CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        target_compile_options(${target_} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-ffast-math -fno-finite-math-only>)
        target_link_libraries(${target_} PRIVATE Threads::Threads)
    endif ()
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND APPLE)
        target_link_libraries(${target_} PRIVATE "-framework CoreFoundation" "-framework Security")
    endif ()
    target_link_libraries(${target_} PRIVATE $<BUILD_INTERFACE:usearch_warnings> $<BUILD_INTERFACE:usearch_sanitizers>)
    target_link_libraries(${target_} PRIVATE $<$<PLATFORM_ID:Windows>:bcrypt>)

    # The define-free engine, and the siblings it reaches as include directories, without inheriting their compile
    # features onto pure-C targets.
    target_link_libraries(${target_} PRIVATE $<BUILD_INTERFACE:usearch_engine_>)
    target_include_directories(${target_} PRIVATE ${PROJECT_BINARY_DIR}/generated)
    target_include_directories(${target_} SYSTEM PRIVATE ${usearch_sibling_includes_})
    # Host-tuned units read the compiler; every other unit takes each sibling's compiled capabilities and instantiates
    # its kits per CPU class, never by a template's default capability, so the class units and the dispatch unit name
    # the same rungs.
    if (arg_HOST AND usearch_host_tuning_)
        target_compile_options(${target_} PRIVATE ${usearch_host_tuning_})
    else ()
        target_compile_options(${target_} PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:${usearch_target_arch_flags_}>")
    endif ()
    if (NOT arg_HOST)
        target_link_libraries(
            ${target_}
            PRIVATE $<BUILD_INTERFACE:numkong::cpu_capabilities_compiled>
                    $<BUILD_INTERFACE:stringzilla::cpu_capabilities_compiled>
                    $<BUILD_INTERFACE:forkunion::cpu_capabilities_compiled>
        )
    endif ()
    set_target_properties(${target_} PROPERTIES CXX_STANDARD 23)

    # Every library holds the `lib` prefix, Windows included, so one file name serves every platform.
    get_target_property(target_type_ ${target_} TYPE)
    if (target_type_ STREQUAL "SHARED_LIBRARY" OR target_type_ STREQUAL "STATIC_LIBRARY")
        set_target_properties(${target_} PROPERTIES PREFIX "lib")
    endif ()

    # Header-only NumKong: each unit inlines the kernels its CPU class runs, and USearch dispatches by CPU class, so no
    # artifact needs NumKong's library or its dispatch points.
    if (arg_SDK)
        target_link_libraries(${target_} PRIVATE $<BUILD_INTERFACE:numkong::cpp>)
    else ()
        target_link_libraries(${target_} PRIVATE $<BUILD_INTERFACE:numkong::header>)
    endif ()

    # SPDK's transports, socket layers and DPDK drivers register from static constructors, so their archives link whole.
    if (USEARCH_WITH_LINUX_SPDK)
        target_compile_definitions(${target_} PRIVATE USEARCH_WITH_LINUX_SPDK=1)
        target_include_directories(${target_} SYSTEM PRIVATE ${usearch_spdk_INCLUDE_DIRS})
        # An object library hands its link items to every consumer, which links the archives whole once already.
        if (NOT target_type_ STREQUAL "OBJECT_LIBRARY")
            # Each library keeps a private SPDK, so its symbols stay inside and never bind another copy's
            target_link_libraries(
                ${target_}
                PRIVATE "-Wl,--whole-archive"
                        "-Wl,-Bstatic"
                        ${usearch_spdk_LDFLAGS}
                        "-Wl,-Bdynamic"
                        "-Wl,--no-whole-archive"
                        ${usearch_spdk_system_STATIC_LDFLAGS}
                        "-Wl,--exclude-libs,ALL"
                        "-Wl,-Bsymbolic"
            )
        endif ()
    endif ()

    # JeMalloc serves the processes this project starts, its executables; the C library links it in `c/`.
    if (USEARCH_WITH_JEMALLOC AND target_type_ STREQUAL "EXECUTABLE")
        target_link_libraries(${target_} PRIVATE ${USEARCH_JEMALLOC_LIBRARY})
    endif ()
endfunction ()

# Adds to @p target the per-dtype units listed after each dense member's name, for the members the build keeps:
# `usearch_dense_dtype_sources(target bf16 a_bf16.cpp f16 a_f16.cpp ...)`. The f32 and f64 units are the suites' own
# references, outside the selection, so their targets list them directly.
function (usearch_dense_dtype_sources target_)
    set(dtype_)
    foreach (argument_ IN LISTS ARGN)
        if (argument_ IN_LIST usearch_DENSE_DTYPES_members_)
            set(dtype_ ${argument_})
        elseif (NOT dtype_)
            message(FATAL_ERROR "${target_} lists \"${argument_}\" under no dense member")
        elseif (dtype_ IN_LIST usearch_DENSE_DTYPES_kept_)
            target_sources(${target_} PRIVATE ${argument_})
        endif ()
    endforeach ()
endfunction ()

# Must be called before "add_subdirectory()", and only when USearch runs the show - a parent project decides its own
# testing story. See https://stackoverflow.com/questions/30250494/ctest-not-detecting-tests.
if (PROJECT_IS_TOP_LEVEL)
    enable_testing()
endif ()

# The punned objects are the C interface's implementation, built only for the targets that link them.
add_subdirectory(src EXCLUDE_FROM_ALL)
if (USEARCH_BUILD_STUB)
    add_subdirectory(src_stub)
    add_library(usearch::static ALIAS usearch_static_stub)
else ()
    add_library(usearch::static ALIAS usearch_static)
endif ()
if (USEARCH_BUILD_TEST)
    add_subdirectory(test)
endif ()
if (USEARCH_BUILD_BENCH)
    add_subdirectory(bench)
endif ()
# The C interface alone, which every binding over it links instead of the engine's headers in `include/`.
add_library(usearch_abi INTERFACE)
add_library(usearch::abi ALIAS usearch_abi)
set_target_properties(usearch_abi PROPERTIES EXPORT_NAME abi)
target_include_directories(
    usearch_abi INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/c> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
add_subdirectory(c)
add_subdirectory(cpp)
if (USEARCH_BUILD_WOLFRAM)
    add_subdirectory(wolfram)
endif ()
if (USEARCH_BUILD_TOOLS)
    add_subdirectory(tools)
endif ()
if (USEARCH_BUILD_PYTHON)
    add_subdirectory(python)
endif ()
if (USEARCH_BUILD_NODE)
    add_subdirectory(javascript)
endif ()

# `find_package(usearch)` names the C headers `usearch::abi`; with the libraries, `usearch::static`, which the Rust crate
# links from, `usearch::shared`, the preview SDK's, and the C++ SDK over the archive, `usearch::cpp`; and on request the
# header-only engine `usearch::header`. Only USearch's own targets export: the siblings are inside the archives, and the
# package finds the installed ones only for `usearch::header`.
if (USEARCH_BUILD_LIBRARIES)
    set(usearch_install_sdk_targets_ usearch_abi usearch_cpp ${usearch_libraries_})
else ()
    set(usearch_install_sdk_targets_ usearch_abi)
endif ()
include(cmake/usearch_install.cmake)

# The C library as SwiftPM links it: an XCFramework on Apple platforms and an SE-0482 artifact bundle elsewhere, packed
# by NumKong's script beside the C headers and their module map. Each build adds its target to the artifact in
# USEARCH_SWIFT_DIRECTORY, so a release fills one artifact from a build per target.
if (USEARCH_BUILD_SWIFT)
    set(USEARCH_SWIFT_DIRECTORY "${PROJECT_BINARY_DIR}" CACHE PATH "Where the Swift artifact lands")
    set(USEARCH_SWIFT_SDK "" CACHE STRING "The Apple SDK the archive targets, like `macosx` or `iphonesimulator`")
    set(USEARCH_SWIFT_TRIPLES "${CMAKE_SYSTEM_PROCESSOR}-unknown-linux-gnu"
        CACHE STRING "Swift target triples the artifact bundle serves"
    )
    if (APPLE)
        set(usearch_swift_target_ -D "NUMKONG_SWIFT_SDK=${USEARCH_SWIFT_SDK}" -D
                                  "NUMKONG_SWIFT_ARCHITECTURE=${CMAKE_OSX_ARCHITECTURES}"
        )
    else ()
        set(usearch_swift_target_ -D "NUMKONG_SWIFT_TRIPLES=$<JOIN:${USEARCH_SWIFT_TRIPLES},,>" -D
                                  "NUMKONG_SWIFT_VERSION=${PROJECT_VERSION}"
        )
    endif ()
    set(usearch_swift_headers_ "${PROJECT_BINARY_DIR}/swift_headers")
    add_custom_target(
        usearch_swift ALL
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "${PROJECT_SOURCE_DIR}/c/usearch"
                "${usearch_swift_headers_}/usearch"
        COMMAND "${CMAKE_COMMAND}" -E copy "${PROJECT_SOURCE_DIR}/include/module.modulemap" "${usearch_swift_headers_}"
        COMMAND
            "${CMAKE_COMMAND}" -D NUMKONG_SWIFT_MODULE=USearchC -D "NUMKONG_SWIFT_ARCHIVE=$<TARGET_FILE:usearch_static>"
            -D "NUMKONG_SWIFT_HEADERS=${usearch_swift_headers_}" -D "NUMKONG_SWIFT_DIRECTORY=${USEARCH_SWIFT_DIRECTORY}"
            ${usearch_swift_target_} -P "${numkong_SOURCE_DIR}/cmake/numkong_swift_artifact.cmake"
        DEPENDS usearch_static
        VERBATIM
    )
endif ()
