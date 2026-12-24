# Windows x64, compiled by Clang and LLD against MinGW-w64's headers, CRT and libstdc++, not run.
#
# ~~~
#   sudo apt install clang lld llvm g++-mingw-w64-x86-64-posix
#   cmake -B build_mingw -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-x86_64-mingw-llvm.cmake -D USEARCH_BUILD_TEST=ON
#   cmake --build build_mingw
# ~~~
#
# The binaries link statically, so a Windows host runs them without MinGW's DLLs.
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
# CC and CXX pick the compiler, as for any CMake build; Clang is the default.
find_program(CMAKE_C_COMPILER NAMES $ENV{CC} clang REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES $ENV{CXX} clang++ REQUIRED)
find_program(CMAKE_AR llvm-ar REQUIRED)
find_program(CMAKE_RANLIB llvm-ranlib REQUIRED)
find_program(CMAKE_RC_COMPILER llvm-windres REQUIRED)
set(CMAKE_C_COMPILER_TARGET x86_64-w64-windows-gnu)
set(CMAKE_CXX_COMPILER_TARGET x86_64-w64-windows-gnu)
set(CMAKE_ASM_COMPILER_TARGET x86_64-w64-windows-gnu)
if (CMAKE_SYSROOT)
    set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
else ()
    set(CMAKE_FIND_ROOT_PATH /usr/x86_64-w64-mingw32)
endif ()
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# Executables link statically, so Windows runs them without MinGW's DLLs, and the POSIX-threaded libstdc++ calls
# winpthreads, which Clang's MinGW driver links only under `-pthread`.
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld -static -pthread")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld -pthread")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=lld -pthread")
