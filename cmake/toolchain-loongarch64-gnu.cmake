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
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu `<triple>-gcc-<major>`, and a host may hold both, so each
# candidate reports its own version and the newest wins.
foreach (tool_ gcc g++)
    file(GLOB candidates_ "/usr/bin/loongarch64-linux-gnu-${tool_}" "/usr/bin/loongarch64-linux-gnu-${tool_}-[1-9]*")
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
find_program(CMAKE_C_COMPILER NAMES ${newest_gcc_} loongarch64-linux-gnu-gcc REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES ${newest_g++_} loongarch64-linux-gnu-g++ REQUIRED)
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
