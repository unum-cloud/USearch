# POWER little-endian Linux with glibc, compiled by GCC, run under QEMU.
#
# ~~~
#   sudo apt install crossbuild-essential-ppc64el qemu-user
#   cmake --preset linux_ppc64le
#   cmake --build --preset linux_ppc64le
#   ctest --preset linux_ppc64le
# ~~~
#
# QEMU emulates a POWER10, which runs the `ibm_power10` class: VSX kernels, `pause_short` waits and ISA 3.0 store
# atomics. `-D CMAKE_SYSROOT=...` builds against another target root, which QEMU then loads libraries from unless
# `QEMU_LD_PREFIX` names one; `-D PPC_QEMU_CPU=...` picks the emulated CPU.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR ppc64le)
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu only `<triple>-gcc-<major>`, whose newest sorts last.
file(GLOB cross_gcc_ "/usr/bin/powerpc64le-linux-gnu-gcc-[1-9][0-9]")
file(GLOB cross_gxx_ "/usr/bin/powerpc64le-linux-gnu-g++-[1-9][0-9]")
if (cross_gcc_ AND cross_gxx_)
    list(GET cross_gcc_ -1 newest_gcc_)
    list(GET cross_gxx_ -1 newest_gxx_)
endif ()
find_program(CMAKE_C_COMPILER NAMES powerpc64le-linux-gnu-gcc ${newest_gcc_} REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES powerpc64le-linux-gnu-g++ ${newest_gxx_} REQUIRED)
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
    set(cross_loader_ "/usr/powerpc64le-linux-gnu")
endif ()
set(PPC_QEMU_CPU
    "power10"
    CACHE STRING "The CPU `qemu-ppc64le` emulates"
)
find_program(cross_runner_ qemu-ppc64le)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${PPC_QEMU_CPU}")
endif ()
