# LoongArch 64 Linux with glibc, compiled by GCC, run under QEMU.
#
# ~~~
#   sudo apt install g++-loongarch64-linux-gnu qemu-user
#   cmake --preset linux_loongarch64
#   cmake --build --preset linux_loongarch64
#   ctest --preset linux_loongarch64
# ~~~
#
# Inputs:
#   -D CMAKE_SYSROOT=...        a target root in place of the Debian layout under `/usr/<triple>`
#   QEMU_LD_PREFIX=...          the guest libraries, from the environment, by default that root
#   -D LOONGARCH_QEMU_CPU=la464 the emulated CPU
#
# QEMU emulates `la464` by default, which runs LSX and LASX and so the `loongson_3a6000` class;
# `-D LOONGARCH_QEMU_CPU=la464,lasx=off` runs the LSX floor.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR loongarch64)
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu only `<triple>-gcc-<major>`, whose newest sorts last.
file(GLOB cross_gcc_ "/usr/bin/loongarch64-linux-gnu-gcc-[1-9][0-9]")
file(GLOB cross_gxx_ "/usr/bin/loongarch64-linux-gnu-g++-[1-9][0-9]")
if (cross_gcc_ AND cross_gxx_)
    list(GET cross_gcc_ -1 newest_gcc_)
    list(GET cross_gxx_ -1 newest_gxx_)
endif ()
find_program(CMAKE_C_COMPILER NAMES loongarch64-linux-gnu-gcc ${newest_gcc_} REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES loongarch64-linux-gnu-g++ ${newest_gxx_} REQUIRED)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# QEMU's loader prefix follows CMAKE_SYSROOT, but not the host's `/` that holds no target loader, else Debian's layout.
if (DEFINED ENV{QEMU_LD_PREFIX})
    set(cross_loader_ "$ENV{QEMU_LD_PREFIX}")
elseif (CMAKE_SYSROOT AND NOT CMAKE_SYSROOT STREQUAL "/")
    set(cross_loader_ "${CMAKE_SYSROOT}")
else ()
    set(cross_loader_ "/usr/loongarch64-linux-gnu")
endif ()
set(LOONGARCH_QEMU_CPU "la464" CACHE STRING "The CPU `qemu-loongarch64` emulates")
find_program(cross_runner_ qemu-loongarch64)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${LOONGARCH_QEMU_CPU}")
endif ()
