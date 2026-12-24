# Fails when a GPU class bundle holds a NumKong or StringZilla kernel or device table: a class unit compiles the
# libraries' building blocks with their GPU floors off, so every entry and global it ships is USearch's own. NVIDIA
# bundles are read with `cuobjdump`, AMD offload bundles split per processor and read with the `llvm-readelf` beside the
# ROCm Clang that compiled them; a vendor with no tool or no processor is skipped.
#
# ~~~
#   cmake -D BUNDLES=build_rocm/src/bundles -D COMPILER=$HIPCXX -D PROCESSORS=gfx942 -P test/cmake/gpu_bundles.cmake
#   cmake -D BUNDLES=build_cuda/src/bundles -D CUOBJDUMP=<cuda>/bin/cuobjdump -P test/cmake/gpu_bundles.cmake
# ~~~
if (PROCESSORS)
    execute_process(
        COMMAND "${COMPILER}" -print-prog-name=clang-offload-bundler OUTPUT_VARIABLE bundler_
        OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY
    )
    execute_process(
        COMMAND "${COMPILER}" -print-prog-name=llvm-readelf OUTPUT_VARIABLE readelf_ OUTPUT_STRIP_TRAILING_WHITESPACE
                                                                                     COMMAND_ERROR_IS_FATAL ANY
    )
endif ()

# A function or global of either library, mangled or not, as both tools print a symbol table's line.
set(library_symbol_ " (FUNC|OBJECT) .* (\\$?(_Z[0-9]+)?(nk|sz)_[^ ]*)$")
# Read as text, a bundle's first bytes gain a character, so the AMD offload bundle's magic compares in hex.
string(HEX "__CLANG_OFFLOAD_BUNDLE__" offload_magic_)
set(checked_ 0)
set(leaks_)
file(GLOB_RECURSE bundles_ "${BUNDLES}/*.bundle")
foreach (bundle_ IN LISTS bundles_)
    file(SIZE "${bundle_}" size_)
    if (size_ EQUAL 0)
        continue()
    endif ()
    file(READ "${bundle_}" magic_ LIMIT 24 HEX)
    set(symbols_ 0)
    if (magic_ STREQUAL offload_magic_)
        if (NOT PROCESSORS)
            continue()
        endif ()
        set(split_ 0)
        foreach (processor_ IN LISTS PROCESSORS)
            set(object_ "${bundle_}.${processor_}.o")
            file(REMOVE "${object_}")
            execute_process(
                COMMAND
                    "${bundler_}" --unbundle --type=o --allow-missing-bundles "--input=${bundle_}"
                    "--targets=hipv4-amdgcn-amd-amdhsa--${processor_}" "--output=${object_}" COMMAND_ERROR_IS_FATAL ANY
            )
            set(object_size_ 0)
            if (EXISTS "${object_}")
                file(SIZE "${object_}" object_size_)
            endif ()
            if (object_size_ EQUAL 0)
                continue()
            endif ()
            math(EXPR split_ "${split_} + 1")
            execute_process(
                COMMAND "${readelf_}" --symbols --wide "${object_}" OUTPUT_FILE "${object_}.symbols"
                                                                                COMMAND_ERROR_IS_FATAL ANY
            )
            file(STRINGS "${object_}.symbols" lines_ REGEX " (FUNC|OBJECT) ")
            list(LENGTH lines_ count_)
            math(EXPR symbols_ "${symbols_} + ${count_}")
            foreach (line_ IN LISTS lines_)
                if (line_ MATCHES "${library_symbol_}")
                    list(APPEND leaks_ "${bundle_}: ${CMAKE_MATCH_2}")
                endif ()
            endforeach ()
        endforeach ()
        if (split_ EQUAL 0)
            message(FATAL_ERROR "${bundle_}: no code object for processors ${PROCESSORS}")
        endif ()
    elseif (CUOBJDUMP)
        execute_process(
            COMMAND "${CUOBJDUMP}" -elf "${bundle_}" OUTPUT_FILE "${bundle_}.elf" COMMAND_ERROR_IS_FATAL ANY
        )
        file(STRINGS "${bundle_}.elf" lines_)
        set(in_symbols_ FALSE)
        foreach (line_ IN LISTS lines_)
            if (line_ MATCHES "^\\.section")
                set(in_symbols_ FALSE)
                if (line_ MATCHES "^\\.section \\.symtab")
                    set(in_symbols_ TRUE)
                endif ()
            elseif (in_symbols_ AND line_ MATCHES " (FUNC|OBJECT) ")
                math(EXPR symbols_ "${symbols_} + 1")
                if (line_ MATCHES "${library_symbol_}")
                    list(APPEND leaks_ "${bundle_}: ${CMAKE_MATCH_2}")
                endif ()
            endif ()
        endforeach ()
        # A release bundle of virtual codes alone carries PTX and no ELF, so its names come from the PTX
        if (symbols_ EQUAL 0)
            execute_process(
                COMMAND "${CUOBJDUMP}" -ptx "${bundle_}" OUTPUT_FILE "${bundle_}.ptx" COMMAND_ERROR_IS_FATAL ANY
            )
            file(STRINGS "${bundle_}.ptx" lines_
                 REGEX "^[ \t]*(\\.(visible|weak)[ \t]+)?\\.(entry|func|const|global)[ \t]"
            )
            foreach (line_ IN LISTS lines_)
                set(symbol_)
                if (line_ MATCHES "\\.entry[ \t]+([A-Za-z0-9_$]+)")
                    set(symbol_ "${CMAKE_MATCH_1}")
                elseif (line_ MATCHES "\\.func.*[ \t]([A-Za-z0-9_$]+)[ \t]*\\(")
                    set(symbol_ "${CMAKE_MATCH_1}")
                elseif (line_ MATCHES "\\.(const|global)[^=]*[ \t]([A-Za-z0-9_$]+)[ \t]*([[;=]|$)")
                    set(symbol_ "${CMAKE_MATCH_2}")
                endif ()
                if (symbol_)
                    math(EXPR symbols_ "${symbols_} + 1")
                    if (symbol_ MATCHES "^\\$?(_Z[0-9]+)?(nk|sz)_")
                        list(APPEND leaks_ "${bundle_}: ${symbol_}")
                    endif ()
                endif ()
            endforeach ()
        endif ()
    else ()
        continue()
    endif ()
    # A bundle always ships its own kernels, so a symbol table read as empty means the tool's format changed.
    if (symbols_ EQUAL 0)
        message(FATAL_ERROR "${bundle_}: read no function or global; did the tool change its symbol table's format?")
    endif ()
    math(EXPR checked_ "${checked_} + 1")
endforeach ()

if (leaks_)
    foreach (leak_ IN LISTS leaks_)
        message(STATUS "${leak_}")
    endforeach ()
    list(LENGTH leaks_ count_)
    message(FATAL_ERROR "${count_} library symbols in USearch's GPU class bundles, listed above")
elseif (checked_ EQUAL 0)
    message(FATAL_ERROR "No GPU class bundle found under ${BUNDLES}")
endif ()
message(STATUS "${checked_} GPU class bundles hold USearch's kernels alone")
