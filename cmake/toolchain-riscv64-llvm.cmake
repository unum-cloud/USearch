# RISC-V 64 Linux with glibc, compiled by Clang and LLD against Debian-layout cross headers, run under QEMU.
#
# ~~~
#   sudo apt install clang lld gcc-riscv64-linux-gnu g++-riscv64-linux-gnu libc6-dev-riscv64-cross qemu-user
#   CC=clang CXX=clang++ cmake --preset linux_riscv64_llvm
#   cmake --build --preset linux_riscv64_llvm
#   ctest --preset linux_riscv64_llvm
# ~~~
#
# Inputs:
#   -D CMAKE_SYSROOT=...  a target root in place of the Debian layout under `/usr/<triple>`
#   QEMU_LD_PREFIX=...    the guest libraries, from the environment, by default that root
#   -D RISCV_QEMU_CPU=... the emulated CPU
#
# QEMU emulates an RVA23 core with Zacas and 256-bit vectors by default, which runs the `alibaba_c930` class;
# `-D RISCV_QEMU_CPU=rv64` runs the RV64GC floor.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
# The compiler runs on the host, so it is searched for outside a given sysroot, whose own `clang` would be the target's.
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
# CC and CXX pick the compiler, as for any CMake build; Clang is the default.
find_program(CMAKE_C_COMPILER NAMES $ENV{CC} clang REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES $ENV{CXX} clang++ REQUIRED)
set(CMAKE_C_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_ASM_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# The `ONLY` modes confine nothing without a root, which would leave the host's own libraries and headers in reach.
if (CMAKE_SYSROOT)
    set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
else ()
    set(CMAKE_FIND_ROOT_PATH /usr/riscv64-linux-gnu)
endif ()
# A foreign host's GNU linker reads no LLVM bitcode for another architecture, which link-time optimization leaves.
set(CMAKE_LINKER_TYPE LLD)
# QEMU's loader prefix follows CMAKE_SYSROOT, but not the host's `/` that holds no target loader, else Debian's layout.
if (DEFINED ENV{QEMU_LD_PREFIX})
    set(cross_loader_ "$ENV{QEMU_LD_PREFIX}")
elseif (CMAKE_SYSROOT AND NOT CMAKE_SYSROOT STREQUAL "/")
    set(cross_loader_ "${CMAKE_SYSROOT}")
else ()
    set(cross_loader_ "/usr/riscv64-linux-gnu")
endif ()
# QEMU's user mode reports Zicbom yet traps `cbo.clean`, so the default core leaves it out.
set(RISCV_QEMU_CPU "rva23s64,zacas=true,vlen=256,zicbom=false" CACHE STRING "The CPU `qemu-riscv64` emulates")
find_program(cross_runner_ qemu-riscv64)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${RISCV_QEMU_CPU}")
endif ()
