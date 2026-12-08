# WebAssembly 32-bit under Emscripten, single-threaded, run under Node.
#
# ~~~
#   source /path/to/emsdk/emsdk_env.sh
#   cmake --preset wasm32_emscripten
#   cmake --build --preset wasm32_emscripten
#   ctest --preset wasm32_emscripten
# ~~~
#
# The module every engine loads: 32-bit and one thread, so it runs in any page, served with cross-origin isolation or
# not. This file includes Emscripten's own toolchain file from `EMSDK`, so plain `cmake` configures it. `emcmake`
# recognises a toolchain file only as the single argument `-DCMAKE_TOOLCHAIN_FILE=…`; given a preset or a `-D` with a
# space, it appends its own file, which then wins.
if (NOT DEFINED ENV{EMSDK})
    message(FATAL_ERROR "Set EMSDK to an Emscripten SDK installation")
endif ()
set(EMSCRIPTEN_SYSTEM_PROCESSOR wasm32)
# Emscripten's own file also names the runner: `node` from the `PATH`.
include("$ENV{EMSDK}/upstream/emscripten/cmake/Modules/Platform/Emscripten.cmake")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-sALLOW_MEMORY_GROWTH -sNODE_HOST_ENV")
