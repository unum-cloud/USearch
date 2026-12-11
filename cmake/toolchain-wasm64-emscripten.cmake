# WebAssembly 64-bit under Emscripten, with threads over one shared memory, run under Node.
#
# ~~~
#   source /path/to/emsdk/emsdk_env.sh
#   cmake --preset wasm64_emscripten
#   cmake --build --preset wasm64_emscripten
#   ctest --preset wasm64_emscripten
# ~~~
#
# Shared memory and 64-bit addressing are whole-module choices, so one file fixes both: the pools spawn Web Workers, and
# the memory passes 4 GB. A page loads it only when cross-origin isolated; Node runs it from 24.21, newer than emsdk's
# bundled 24.19. This file includes Emscripten's own toolchain file from `EMSDK`, so plain `cmake` configures it.
# `emcmake` recognises a toolchain file only as the single argument `-DCMAKE_TOOLCHAIN_FILE=…`; given a preset or a `-D`
# with a space, it appends its own file, which then wins.
if (NOT DEFINED ENV{EMSDK})
    message(FATAL_ERROR "Set EMSDK to an Emscripten SDK installation")
endif ()
set(EMSCRIPTEN_SYSTEM_PROCESSOR wasm64)
# Emscripten's file reads the address width off CMAKE_C_FLAGS at each load, before CMake would seed it from `_INIT`.
set(CMAKE_C_FLAGS "$ENV{CFLAGS} -pthread --target=wasm64" CACHE STRING
                                                                "Flags used by the C compiler during all build types."
)
# Emscripten's own file also names the runner: `node` from the `PATH`.
include("$ENV{EMSDK}/upstream/emscripten/cmake/Modules/Platform/Emscripten.cmake")
set(CMAKE_CXX_FLAGS_INIT "-pthread --target=wasm64")
set(CMAKE_EXE_LINKER_FLAGS_INIT
    "-pthread --target=wasm64 -sPROXY_TO_PTHREAD -sALLOW_MEMORY_GROWTH -sEXIT_RUNTIME=1 -sNODE_HOST_ENV"
)
