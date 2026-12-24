# AArch64 Linux with glibc, compiled by GCC, run under QEMU.
#
# ~~~
#   sudo apt install crossbuild-essential-arm64 qemu-user
#   cmake -B build_aarch64_gnu -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64-gnu.cmake -D USEARCH_BUILD_LIBRARIES=ON \
#       -D USEARCH_BUILD_TEST=ON
#   cmake --build build_aarch64_gnu --target usearch_test_c usearch_test_cpp
#   ctest --test-dir build_aarch64_gnu -R "^usearch_test_(c|cpp)$"
# ~~~
#
# GCC's own driver supplies the SME runtime routines the streaming kernels call, which is why this file holds no link
# flags where the LLVM sibling does. `-D CMAKE_SYSROOT=...` builds against another target root, which QEMU then loads
# libraries from unless `QEMU_LD_PREFIX` names one; `-D AARCH64_QEMU_CPU=...` picks the emulated CPU.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu `<triple>-gcc-<major>`, and a host may hold both, so each
# candidate reports its own version and the newest wins.
foreach (tool_ gcc g++)
    file(GLOB candidates_ "/usr/bin/aarch64-linux-gnu-${tool_}" "/usr/bin/aarch64-linux-gnu-${tool_}-[1-9]*")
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
find_program(CMAKE_C_COMPILER NAMES ${newest_gcc_} aarch64-linux-gnu-gcc REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES ${newest_g++_} aarch64-linux-gnu-g++ REQUIRED)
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
    set(cross_loader_ "/usr/aarch64-linux-gnu")
endif ()
set(AARCH64_QEMU_CPU "max" CACHE STRING "The CPU `qemu-aarch64` emulates")
find_program(cross_runner_ qemu-aarch64)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_};-cpu;${AARCH64_QEMU_CPU}")
endif ()
