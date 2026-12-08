# AArch64 Linux with glibc, compiled by Clang and LLD against Debian-layout cross headers, run under QEMU.
#
# ~~~
#   sudo apt install clang lld crossbuild-essential-arm64 qemu-user
#   CC=clang CXX=clang++ cmake --preset linux_arm64
#   cmake --build --preset linux_arm64
#   ctest --preset linux_arm64
# ~~~
#
# QEMU's `-cpu max` holds LSE, RCPC and SVE2, so every Arm CPU class the library compiles runs, `aws_g2` and `aws_g5`
# included. `-D CMAKE_SYSROOT=...` builds against another target root, which QEMU then loads libraries from unless
# `QEMU_LD_PREFIX` names one; `-D AARCH64_QEMU_CPU=...` picks the emulated CPU.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
# CC and CXX pick the compiler, as for any CMake build; Clang is the default.
find_program(CMAKE_C_COMPILER NAMES $ENV{CC} clang REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES $ENV{CXX} clang++ REQUIRED)
set(CMAKE_C_COMPILER_TARGET aarch64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET aarch64-linux-gnu)
set(CMAKE_ASM_COMPILER_TARGET aarch64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# The `ONLY` modes confine nothing without a root, which would leave the host's own libraries and headers in reach.
if (CMAKE_SYSROOT)
    set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
else ()
    set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu)
endif ()
# SME's lazy ZA saves call `__arm_tpidr2_save` and `__arm_tpidr2_restore`, which only GCC's `libgcc_eh.a` defines here,
# hidden, so `-u` pulls them in, and LLD resolves them after LTO where `ld.bfd` would drop the members first.
set(cross_link_flags_ "-fuse-ld=lld -Wl,-u,__arm_tpidr2_save -Wl,-u,__arm_tpidr2_restore -lgcc_eh")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${cross_link_flags_}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${cross_link_flags_}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${cross_link_flags_}")
# QEMU's loader prefix follows CMAKE_SYSROOT, but not the host's `/` that holds no target loader, else Debian's layout.
if (DEFINED ENV{QEMU_LD_PREFIX})
    set(cross_loader_ "$ENV{QEMU_LD_PREFIX}")
elseif (CMAKE_SYSROOT AND NOT CMAKE_SYSROOT STREQUAL "/")
    set(cross_loader_ "${CMAKE_SYSROOT}")
else ()
    set(cross_loader_ "/usr/aarch64-linux-gnu")
endif ()
set(AARCH64_QEMU_CPU
    "max"
    CACHE STRING "The CPU `qemu-aarch64` emulates"
)
find_program(cross_runner_ qemu-aarch64)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${AARCH64_QEMU_CPU}")
endif ()
