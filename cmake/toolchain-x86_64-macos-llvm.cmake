# macOS 26 x86-64, compiled by Clang against a macOS SDK as far as static libraries, as linking needs Apple's tools.
#
# ~~~
#   sudo apt install clang llvm
#   export SDKROOT=/path/to/MacOSX.sdk
#   cmake -B build_macos -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-x86_64-macos-llvm.cmake
#   cmake --build build_macos --target usearch_static
# ~~~
if ("$ENV{SDKROOT}" STREQUAL "" OR NOT IS_DIRECTORY "$ENV{SDKROOT}/usr/include")
    message(FATAL_ERROR "Set SDKROOT to a macOS SDK, or a tree holding its usr/include")
endif ()
set(CMAKE_SYSTEM_NAME Darwin)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_OSX_SYSROOT "$ENV{SDKROOT}")
set(CMAKE_OSX_DEPLOYMENT_TARGET 26.0)
# CC and CXX pick the compiler, as for any CMake build; Clang is the default.
find_program(CMAKE_C_COMPILER NAMES $ENV{CC} clang REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES $ENV{CXX} clang++ REQUIRED)
find_program(CMAKE_AR llvm-ar REQUIRED)
find_program(CMAKE_RANLIB llvm-ranlib REQUIRED)
set(CMAKE_C_COMPILER_TARGET x86_64-apple-macos26)
set(CMAKE_CXX_COMPILER_TARGET x86_64-apple-macos26)
set(CMAKE_ASM_COMPILER_TARGET x86_64-apple-macos26)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
