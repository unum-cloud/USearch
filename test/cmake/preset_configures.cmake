# Configures one cross preset into a scratch tree and checks what a developer relies on: that it configures, that its
# tests run under the emulator its toolchain names, and that it keeps the CPU class its target is for. Exits 77, which
# CTest reports as skipped, when the preset's compiler, linker or target C library is absent, or older than the floor.
#
# ~~~
#   cmake -D PRESET=linux_riscv64 -D CLASS=alibaba_c930 -D SOURCE=. -D SCRATCH=build_presets/linux_riscv64 \
#         -D NUMKONG=../NumKong -D FORKUNION=../ForkUnion -D STRINGZILLA=../StringZilla -D SMASHTABLE=../SmashTable \
#         -P test/cmake/preset_configures.cmake
# ~~~
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" --preset "${PRESET}" --fresh -S "${SOURCE}" -B "${SCRATCH}"
        "-DFETCHCONTENT_SOURCE_DIR_NUMKONG=${NUMKONG}" "-DFETCHCONTENT_SOURCE_DIR_FORKUNION=${FORKUNION}"
        "-DFETCHCONTENT_SOURCE_DIR_STRINGZILLA=${STRINGZILLA}" "-DFETCHCONTENT_SOURCE_DIR_SMASHTABLE=${SMASHTABLE}"
    WORKING_DIRECTORY "${SOURCE}"
    OUTPUT_VARIABLE log_
    ERROR_VARIABLE log_
    RESULT_VARIABLE status_
)
if (NOT status_ EQUAL 0)
    if (log_ MATCHES "Could not find CMAKE_(C|CXX)_COMPILER"
        OR log_ MATCHES "No CMAKE_C_COMPILER could be found"
        OR log_ MATCHES "needs [A-Za-z]+ [0-9]+ or newer"
        OR log_ MATCHES "is not able to compile a simple test program"
    )
        message(
            STATUS "${PRESET}: its compiler, linker or target C library is absent here, or older than the floor, so "
                   "the case skips"
        )
        cmake_language(EXIT 77)
    endif ()
    message(FATAL_ERROR "${PRESET} failed to configure:\n${log_}")
endif ()
# The emulator is a toolchain variable, not a cached one, so the registered test commands show what runs.
execute_process(
    COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${SCRATCH}" --show-only=json-v1 OUTPUT_VARIABLE tests_
    RESULT_VARIABLE listed_
)
set(first_command_)
if (listed_ EQUAL 0 AND tests_ MATCHES "\"command\"[ \t\r\n]*:[ \t\r\n]*\\[[ \t\r\n]*\"([^\"]*)\"")
    set(first_command_ "${CMAKE_MATCH_1}")
endif ()
if (NOT first_command_ MATCHES "qemu-")
    message(FATAL_ERROR "${PRESET} runs its tests under no QEMU emulator: '${first_command_}'")
endif ()
if (CLASS AND NOT log_ MATCHES "USearch: multiversioned above [^\n]*: [^\n]*${CLASS}")
    message(FATAL_ERROR "${PRESET} keeps no ${CLASS} class:\n${log_}")
endif ()
message(STATUS "${PRESET}: configures, runs under ${first_command_}, keeps '${CLASS}'")
