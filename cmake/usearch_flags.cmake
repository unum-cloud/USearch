# The warning flags and sanitizers USearch's own targets take through `usearch_warnings` and `usearch_sanitizers`.

# Warnings apply to USearch's own targets only, so fetched dependencies build with their own flags.
# Only C and C++ units take them, since nvcc rejects the host spellings.
# The C interface takes named arguments as partially designated structs, leaving the rest zeroed.
add_library(usearch_warnings INTERFACE)
if (MSVC)
    # `/W4` is the level `-Wall -Wextra` reach elsewhere, and C4068 is the unknown pragma the other compilers skip.
    # C4996 flags the portable C library calls MSVC deprecates in favour of its own `_s` spellings.
    target_compile_options(usearch_warnings INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:/W4;/wd4068;/wd4996;/bigobj>")
    # The conformance switches MSVC leaves off by default, which every other supported compiler behaves as.
    target_compile_options(usearch_warnings INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor;/utf-8>")
    # The C compiler rejects the two that exist only for C++.
    target_compile_options(usearch_warnings INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:/permissive-;/Zc:__cplusplus>")
    if (USEARCH_WERROR)
        target_compile_options(usearch_warnings INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:/WX>")
    endif ()
else ()
    target_compile_options(
        usearch_warnings
        INTERFACE
            "$<$<COMPILE_LANGUAGE:C,CXX>:-Wall;-Wextra;-Wno-unknown-pragmas;-Wno-missing-field-initializers>"
            # CPython's slot tables store functions as `void *`, which POSIX guarantees and ISO C's pedantic mode rejects.
            "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<NOT:$<STREQUAL:$<TARGET_PROPERTY:TYPE>,MODULE_LIBRARY>>>:-Wpedantic>"
            "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:Clang,AppleClang>>:-Wdocumentation>"
    )
    if (USEARCH_WERROR)
        target_compile_options(usearch_warnings INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:-Werror>")
    endif ()
endif ()

# Diagnostics stop after `USEARCH_MAX_ERRORS` errors and keep their colors through Ninja's buffered output.
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(
        usearch_warnings
        INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:-fmax-errors=${USEARCH_MAX_ERRORS};-fdiagnostics-color=always>"
    )
elseif (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(usearch_warnings INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:-Wfatal-errors;-fcolor-diagnostics>")
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(usearch_warnings INTERFACE -w -ferror-limit=${USEARCH_MAX_ERRORS})
endif ()

# Sanitizers instrument USearch's own targets and the sibling headers they compile.
# Fetched dependencies keep their own flags, and `usearch_siblings.cmake` hands the choice to the siblings' switches.
# The build type alone picks the optimization level, so an instrumented RelWithDebInfo build stays comparable.
# The frame pointer only matters where the units compile, and MSVC links its sanitizer runtime by itself.
add_library(usearch_sanitizers INTERFACE)
if (USEARCH_BUILD_SANITIZERS STREQUAL "address")
    if (MSVC)
        set(usearch_sanitizer_flags_ /fsanitize=address)
    else ()
        set(usearch_sanitizer_flags_ -fsanitize=address,undefined)
    endif ()
elseif (USEARCH_BUILD_SANITIZERS STREQUAL "thread")
    if (MSVC)
        message(FATAL_ERROR "MSVC has no ThreadSanitizer, so USEARCH_BUILD_SANITIZERS=thread needs Clang or GCC")
    endif ()
    set(usearch_sanitizer_flags_ -fsanitize=thread)
elseif (NOT USEARCH_BUILD_SANITIZERS STREQUAL "off")
    message(FATAL_ERROR "USEARCH_BUILD_SANITIZERS is off, address or thread, not '${USEARCH_BUILD_SANITIZERS}'")
endif ()
if (usearch_sanitizer_flags_ AND MSVC)
    target_compile_options(usearch_sanitizers INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:${usearch_sanitizer_flags_}>")
elseif (usearch_sanitizer_flags_)
    target_compile_options(
        usearch_sanitizers INTERFACE "$<$<COMPILE_LANGUAGE:C,CXX>:${usearch_sanitizer_flags_};-fno-omit-frame-pointer>"
    )
    target_link_options(usearch_sanitizers INTERFACE "$<$<LINK_LANGUAGE:C,CXX>:${usearch_sanitizer_flags_}>")
endif ()

# The WASI SDK's default C++ runtime lacks exceptions, so every C++ unit, fetched ones too, compiles without them.
if (CMAKE_SYSTEM_NAME STREQUAL "WASI")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>")
endif ()

# Shipped objects name no build paths, so two checkouts build the same bytes.
set(usearch_path_map_ "$<IF:$<CXX_COMPILER_ID:MSVC>,/pathmap:,-ffile-prefix-map=>${PROJECT_SOURCE_DIR}=.")
add_compile_options(
    "$<$<CONFIG:Release,MinSizeRel>:$<$<COMPILE_LANGUAGE:C,CXX>:${usearch_path_map_}>>"
    "$<$<CONFIG:Release,MinSizeRel>:$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${usearch_path_map_}>>"
)

# The presets' build types, set before any dependency joins, so fetched units compile alike.
set(CMAKE_C_FLAGS_CHECK "-O0 -g0 -DNDEBUG")
set(CMAKE_CXX_FLAGS_CHECK "-O0 -g0 -DNDEBUG")
set(CMAKE_CUDA_FLAGS_CHECK "-O0 -Xcicc -O1 -Xptxas -O0 -DNDEBUG")
set(CMAKE_C_FLAGS_PROFILE "-O3 -g -DNDEBUG")
set(CMAKE_CXX_FLAGS_PROFILE "-O3 -g -DNDEBUG")
set(CMAKE_C_FLAGS_DEVELOP "-O2 -gline-tables-only -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEVELOP "-O2 -gline-tables-only -DNDEBUG")
set(CMAKE_CUDA_FLAGS_DEVELOP "-O2 -lineinfo -DNDEBUG")
set(CMAKE_C_FLAGS_TRACE "${CMAKE_C_FLAGS_DEVELOP}")
set(CMAKE_CXX_FLAGS_TRACE "${CMAKE_CXX_FLAGS_DEVELOP} -ftime-trace")
set(CMAKE_CUDA_FLAGS_TRACE "${CMAKE_CUDA_FLAGS_DEVELOP}")
set(CMAKE_C_FLAGS_SANITIZE "-O1 -g -DNDEBUG -fno-omit-frame-pointer")
set(CMAKE_CXX_FLAGS_SANITIZE "-O1 -g -DNDEBUG -fno-omit-frame-pointer")
if (MSVC AND CMAKE_BUILD_TYPE MATCHES "^(Check|Profile|Develop|Trace|Sanitize)$")
    message(FATAL_ERROR "MSVC rejects the Clang levels of the ${CMAKE_BUILD_TYPE} build type; name Debug, Release, "
                        "RelWithDebInfo or MinSizeRel"
    )
endif ()
