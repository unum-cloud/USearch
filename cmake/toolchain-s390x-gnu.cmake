# IBM Z Linux with glibc, big-endian, compiled by GCC, run under QEMU.
#
# ~~~
#   sudo apt install crossbuild-essential-s390x qemu-user
#   cmake -B build_s390x_gnu -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-s390x-gnu.cmake -D USEARCH_BUILD_LIBRARIES=ON \
#       -D USEARCH_BUILD_TEST=ON
#   cmake --build build_s390x_gnu --target usearch_test_c usearch_test_cpp
#   ctest --test-dir build_s390x_gnu -R "^usearch_test_(c|cpp)$"
# ~~~
#
# The only big-endian target, so it is what exercises the checkpoint's byte-order conversion rather than leaving it dead
# - keep it in any sweep that touches serialization. `-D CMAKE_SYSROOT=...` builds against another target root, which
# QEMU then loads libraries from unless `QEMU_LD_PREFIX` names one.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR s390x)
# Debian and Fedora name a cross GCC `<triple>-gcc`, Ubuntu only `<triple>-gcc-<major>`, whose newest sorts last.
file(GLOB cross_gcc_ "/usr/bin/s390x-linux-gnu-gcc-[1-9][0-9]")
file(GLOB cross_gxx_ "/usr/bin/s390x-linux-gnu-g++-[1-9][0-9]")
if (cross_gcc_ AND cross_gxx_)
    list(GET cross_gcc_ -1 newest_gcc_)
    list(GET cross_gxx_ -1 newest_gxx_)
endif ()
find_program(CMAKE_C_COMPILER NAMES s390x-linux-gnu-gcc ${newest_gcc_} REQUIRED)
find_program(CMAKE_CXX_COMPILER NAMES s390x-linux-gnu-g++ ${newest_gxx_} REQUIRED)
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
    set(cross_loader_ "/usr/s390x-linux-gnu")
endif ()
find_program(cross_runner_ qemu-s390x)
if (cross_runner_)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${cross_runner_};-L;${cross_loader_}")
endif ()
