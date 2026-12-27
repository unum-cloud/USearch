# The brute-force stand-in for the C interface: a separate library defining the same symbols a different way, so any
# consumer - a binding suite, a downstream SDK, a bisect - runs in seconds against the ABI instead of waiting on a build
# of the engine. It needs the headers and ForkUnion's header-only core, whose atomic references the shared utilities
# reach - no instantiation grid, no engine sources - so it skips `usearch_setup_target` deliberately and sets by hand
# the few properties consumers depend on. The one runtime it does resolve is the platform's threads, since the stand-ins
# keep the headers' concurrency promises with a `std::shared_mutex` rather than a comment.
#
# The file names match what `c/` produces - `libusearch_shared` and `libusearch_static` - and sit in a directory of
# their own, so a suite chooses an implementation with one `-L` and the two libraries can never shadow one another.
# The Arrow interface is the engine's own `src/arrow.cpp`, copied into the build tree so that its `lib.hpp` resolves to
# this directory's, which answers its arena questions over host pages.
configure_file(${PROJECT_SOURCE_DIR}/src/arrow.cpp ${CMAKE_CURRENT_BINARY_DIR}/arrow.cpp COPYONLY)
set(usearch_stub_sources_ types.cpp dense.cpp sequence.cpp shapes.cpp geospatial.cpp
                          ${CMAKE_CURRENT_BINARY_DIR}/arrow.cpp
)
# `usearch_version_name` answers VERSION whole, a candidate's suffix included; the C macros keep its numbers.
set_source_files_properties(
    types.cpp PROPERTIES COMPILE_DEFINITIONS "USEARCH_VERSION_NAME=\"${usearch_version_name_}\""
)

find_package(Threads REQUIRED)

add_library(usearch_shared_stub SHARED ${usearch_stub_sources_})
add_library(usearch_static_stub STATIC ${usearch_stub_sources_})
add_library(${PROJECT_NAME}::shared_stub ALIAS usearch_shared_stub)
add_library(${PROJECT_NAME}::static_stub ALIAS usearch_static_stub)

foreach (target_ usearch_shared_stub usearch_static_stub)
    target_include_directories(
        ${target_} PRIVATE ${PROJECT_SOURCE_DIR}/c ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}
                           ${PROJECT_SOURCE_DIR}/src ${PROJECT_BINARY_DIR}/generated
    )
    target_link_libraries(${target_} PRIVATE Threads::Threads forkunion::header smashtable::header fmt::fmt-header-only)
    target_compile_definitions(${target_} PRIVATE USEARCH_EXPORTING=1)
    set_target_properties(
        ${target_}
        PROPERTIES PREFIX "lib"
                   POSITION_INDEPENDENT_CODE ON
                   CXX_STANDARD 23
                   CXX_STANDARD_REQUIRED ON
                   LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/stub"
                   ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/stub"
                   RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/stub"
    )
    # The root pins every configuration's directory too, and those outrank the plain ones above.
    foreach (configuration_ DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(
            ${target_}
            PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}/stub"
                       ARCHIVE_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}/stub"
                       RUNTIME_OUTPUT_DIRECTORY_${configuration_} "${CMAKE_BINARY_DIR}/stub"
        )
    endforeach ()
endforeach ()

set_target_properties(usearch_shared_stub PROPERTIES OUTPUT_NAME "usearch_shared")
set_target_properties(usearch_static_stub PROPERTIES OUTPUT_NAME "usearch_static")

# A stand-in is not part of the published package, so it stays out of the export set and installs under a subdirectory
# of its own, where it cannot shadow the engine's library.
if (USEARCH_INSTALL)
    install(
        TARGETS usearch_shared_stub usearch_static_stub
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/usearch-stub
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}/usearch-stub
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}/usearch-stub
    )
endif ()
