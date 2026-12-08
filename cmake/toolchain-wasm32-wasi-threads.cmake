# WebAssembly 32-bit under WASI Preview 1 with threads over one shared memory, run under Wasmtime.
#
# ~~~
#   curl https://wasmtime.dev/install.sh -sSf | bash -s -- --version v36.0.23
#   ln -sf wasmtime ~/.wasmtime/bin/wasmtime-threads
#   export WASI_SDK_PATH=~/wasi-sdk # unpacked from github.com/WebAssembly/wasi-sdk/releases
#   cmake --preset wasm32_wasi_threads
#   cmake --build --preset wasm32_wasi_threads
#   ctest --preset wasm32_wasi_threads
# ~~~
#
# The runner is found as `wasmtime-threads`, so the Wasmtime LTS that still spawns wasi-threads can sit beside a newer
# `wasmtime`.
if (NOT DEFINED ENV{WASI_SDK_PATH})
    message(FATAL_ERROR "Set WASI_SDK_PATH to a WASI SDK installation")
endif ()
# The SDK's threaded file sets plain flags that hide CFLAGS and LDFLAGS, so its single-threaded one is the base.
include("$ENV{WASI_SDK_PATH}/share/cmake/wasi-sdk-p1.cmake")
# The SDK's sysroot keeps the threaded libraries under `wasm32-wasip1-threads` alone.
set(CMAKE_C_COMPILER_TARGET wasm32-wasip1-threads)
set(CMAKE_CXX_COMPILER_TARGET wasm32-wasip1-threads)
set(CMAKE_ASM_COMPILER_TARGET wasm32-wasip1-threads)
# The SDK's own file sets the `ONLY` find modes but no root, which leaves `find_*` searching the host.
set(CMAKE_FIND_ROOT_PATH "$ENV{WASI_SDK_PATH}/share/wasi-sysroot")
set(CMAKE_C_FLAGS_INIT "-pthread")
set(CMAKE_CXX_FLAGS_INIT "-pthread")
# The runtime hands in one shared memory, which stops at its initial size unless given a ceiling, and holds every stack.
set(CMAKE_EXE_LINKER_FLAGS_INIT
    "-Wl,--import-memory -Wl,--export-memory -Wl,--max-memory=2147483648 -Wl,-z,stack-size=1048576"
)
# Wasmtime past 46 dropped WASI threads, so an LTS build named `wasmtime-threads` wins over a newer `wasmtime`.
find_program(wasi_runner_ NAMES wasmtime-threads wasmtime)
if (wasi_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR
        "${wasi_runner_};run;-W;relaxed-simd=y,threads=y,exceptions=y;-S;threads=y,inherit-env=y;--dir;.;--dir;${CMAKE_BINARY_DIR}"
        CACHE STRING "Runs the threaded WASI programs"
    )
endif ()
