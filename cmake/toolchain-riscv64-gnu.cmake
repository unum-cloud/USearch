# RISC-V 64 Linux with glibc, compiled by GCC, run under QEMU.
#
# ~~~
#   sudo apt install gcc-riscv64-linux-gnu g++-riscv64-linux-gnu libc6-dev-riscv64-cross qemu-user
#   cmake --preset linux_riscv64
#   cmake --build --preset linux_riscv64
#   ctest --preset linux_riscv64
# ~~~
#
# QEMU emulates an RVA23 core with Zacas and 256-bit vectors, which runs the `alibaba_c930` class and the RVA23 builds
# of the distribution's C library. `-D CMAKE_SYSROOT=...` builds against another target root, which QEMU then loads
# libraries from unless `QEMU_LD_PREFIX` names one; `-D RISCV_QEMU_CPU=...` picks the emulated CPU.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu only `<triple>-gcc-<major>`, whose newest sorts last.
file(GLOB cross_gcc_ "/usr/bin/riscv64-linux-gnu-gcc-[1-9][0-9]")
file(GLOB cross_gxx_ "/usr/bin/riscv64-linux-gnu-g++-[1-9][0-9]")
if (cross_gcc_ AND cross_gxx_)
    list(GET cross_gcc_ -1 newest_gcc_)
    list(GET cross_gxx_ -1 newest_gxx_)
endif ()
find_program(CMAKE_C_COMPILER NAMES riscv64-linux-gnu-gcc ${newest_gcc_} REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES riscv64-linux-gnu-g++ ${newest_gxx_} REQUIRED)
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
    set(cross_loader_ "/usr/riscv64-linux-gnu")
endif ()
# QEMU's user mode reports Zicbom yet traps `cbo.clean`, so the default core leaves it out.
set(RISCV_QEMU_CPU
    "rva23s64,zacas=true,vlen=256,zicbom=false"
    CACHE STRING "The CPU `qemu-riscv64` emulates"
)
find_program(cross_runner_ qemu-riscv64)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${RISCV_QEMU_CPU}")
endif ()
