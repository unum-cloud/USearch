# 32-bit Arm Linux with glibc, hard-float, compiled by GCC, run under QEMU.
#
# ~~~
#   sudo apt install crossbuild-essential-armhf qemu-user
#   cmake --preset linux_armv7
#   cmake --build --preset linux_armv7
#   ctest --preset linux_armv7
# ~~~
#
# The one 32-bit Linux target, so it is what catches a `std::size_t` assumed to be eight bytes. `-D CMAKE_SYSROOT=...`
# builds against another target root, which QEMU then loads libraries from unless `QEMU_LD_PREFIX` names one;
# `-D ARMV7_QEMU_CPU=...` picks the emulated CPU.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR armv7)
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu only `<triple>-gcc-<major>`, whose newest sorts last.
file(GLOB cross_gcc_ "/usr/bin/arm-linux-gnueabihf-gcc-[1-9][0-9]")
file(GLOB cross_gxx_ "/usr/bin/arm-linux-gnueabihf-g++-[1-9][0-9]")
if (cross_gcc_ AND cross_gxx_)
    list(GET cross_gcc_ -1 newest_gcc_)
    list(GET cross_gxx_ -1 newest_gxx_)
endif ()
find_program(CMAKE_C_COMPILER NAMES arm-linux-gnueabihf-gcc ${newest_gcc_} REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES arm-linux-gnueabihf-g++ ${newest_gxx_} REQUIRED)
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
    set(cross_loader_ "/usr/arm-linux-gnueabihf")
endif ()
set(ARMV7_QEMU_CPU
    "max"
    CACHE STRING "The CPU `qemu-arm` emulates"
)
find_program(cross_runner_ qemu-arm)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${ARMV7_QEMU_CPU}")
endif ()
