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
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu `<triple>-gcc-<major>`, and a host may hold both, so each
# candidate reports its own version and the newest wins.
foreach (tool_ gcc g++)
    file(GLOB candidates_ "/usr/bin/arm-linux-gnueabihf-${tool_}" "/usr/bin/arm-linux-gnueabihf-${tool_}-[1-9]*")
    set(newest_version_ 0)
    foreach (candidate_ IN LISTS candidates_)
        execute_process(
            COMMAND "${candidate_}" -dumpfullversion OUTPUT_VARIABLE version_ OUTPUT_STRIP_TRAILING_WHITESPACE
                                                                              ERROR_QUIET
        )
        if (version_ VERSION_GREATER newest_version_)
            set(newest_version_ "${version_}")
            set(newest_${tool_}_ "${candidate_}")
        endif ()
    endforeach ()
endforeach ()
find_program(CMAKE_C_COMPILER NAMES ${newest_gcc_} arm-linux-gnueabihf-gcc REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES ${newest_g++_} arm-linux-gnueabihf-g++ REQUIRED)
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
set(ARMV7_QEMU_CPU "max" CACHE STRING "The CPU `qemu-arm` emulates")
find_program(cross_runner_ qemu-arm)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${ARMV7_QEMU_CPU}")
endif ()
