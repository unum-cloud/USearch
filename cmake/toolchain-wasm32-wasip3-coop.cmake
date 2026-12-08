# WebAssembly 32-bit under WASI Preview 3 with cooperative threads over the SDK's experimental sysroot, run under
# Wasmtime.
#
# ~~~
#   curl https://wasmtime.dev/install.sh -sSf | bash
#   export WASI_SDK_PATH=~/wasi-sdk # unpacked from github.com/WebAssembly/wasi-sdk/releases
#   cmake -B build_wasm32_wasip3_coop -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-wasm32-wasip3-coop.cmake \
#       -D USEARCH_BUILD_LIBRARIES=ON -D USEARCH_BUILD_TEST=ON
#   cmake --build build_wasm32_wasip3_coop --target usearch_test_c
#   ctest --test-dir build_wasm32_wasip3_coop -R "^usearch_test_c$"
# ~~~
#
# Cooperative threads share one memory without WebAssembly shared memory or `memory.atomic.wait`.
if (NOT DEFINED ENV{WASI_SDK_PATH})
    message(FATAL_ERROR "Set WASI_SDK_PATH to a WASI SDK installation")
endif ()
include("$ENV{WASI_SDK_PATH}/share/cmake/wasi-sdk-p3.cmake")
set(CMAKE_SYSROOT "$ENV{WASI_SDK_PATH}/share/wasi-sysroot/experimental-coop-threads")
if (NOT EXISTS "${CMAKE_SYSROOT}/include/wasm32-wasip3/pthread.h")
    message(FATAL_ERROR "The WASI SDK at WASI_SDK_PATH lacks the experimental cooperative threads sysroot")
endif ()
set(CMAKE_C_FLAGS_INIT "-pthread")
set(CMAKE_CXX_FLAGS_INIT "-pthread")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Wl,-z,stack-size=1048576")
find_program(wasi_runner_ wasmtime)
if (wasi_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR
        "${wasi_runner_};run;-W;component-model-threading=y,exceptions=y;-S;inherit-env=y;--dir;.;--dir;${CMAKE_BINARY_DIR}"
        CACHE STRING "The runtime CTest runs each test under"
    )
endif ()
