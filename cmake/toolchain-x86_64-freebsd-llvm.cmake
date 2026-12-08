# FreeBSD 14.5 x86-64, compiled by Clang and LLD against an unpacked FreeBSD base, not run.
#
# ~~~
#   sudo apt install clang lld
#   curl -O https://download.freebsd.org/releases/amd64/14.5-RELEASE/base.txz
#   mkdir freebsd-sysroot && tar -xJf base.txz -C freebsd-sysroot ./usr/include ./usr/lib ./lib
#   export FREEBSD_SYSROOT=$PWD/freebsd-sysroot
#   cmake -B build_freebsd -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-x86_64-freebsd-llvm.cmake -D USEARCH_BUILD_TEST=ON
#   cmake --build build_freebsd
# ~~~
if ("$ENV{FREEBSD_SYSROOT}" STREQUAL "" OR NOT IS_DIRECTORY "$ENV{FREEBSD_SYSROOT}/usr/include")
    message(FATAL_ERROR "Set FREEBSD_SYSROOT to an unpacked FreeBSD base.txz")
endif ()
set(CMAKE_SYSTEM_NAME FreeBSD)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_SYSROOT "$ENV{FREEBSD_SYSROOT}")
# CC and CXX pick the compiler, as for any CMake build; Clang is the default.
find_program(CMAKE_C_COMPILER NAMES $ENV{CC} clang REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES $ENV{CXX} clang++ REQUIRED)
set(CMAKE_C_COMPILER_TARGET x86_64-unknown-freebsd14.5)
set(CMAKE_CXX_COMPILER_TARGET x86_64-unknown-freebsd14.5)
set(CMAKE_ASM_COMPILER_TARGET x86_64-unknown-freebsd14.5)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# The sysroot's libc++ headers, not the host Clang's newer ones, which name symbols FreeBSD's libc++ lacks.
set(CMAKE_CXX_FLAGS_INIT "-nostdinc++ -isystem $ENV{FREEBSD_SYSROOT}/usr/include/c++/v1")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=lld")
