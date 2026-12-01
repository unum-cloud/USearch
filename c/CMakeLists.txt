# The C interface lives in `c/usearch/*.h` and its implementation and libraries in `src/`, so this directory holds only
# the headers and the smoke test that proves the two agree.

if (USEARCH_BUILD_TEST AND USEARCH_BUILD_LIBRARIES)
    add_executable(usearch_test_c test.c)
    usearch_setup_target(usearch_test_c)
    target_link_libraries(usearch_test_c PRIVATE ${USEARCH_PUNNED_LIBRARIES})
    add_test(NAME usearch_test_c COMMAND usearch_test_c)

    # Export the dynamic symbol table so `backtrace_symbols_fd` can resolve function names when the in-test crash
    # handler fires.
    set_target_properties(usearch_test_c PROPERTIES ENABLE_EXPORTS ON)
endif ()

# The same suite against the brute-force stand-in in `src_stub/`, so a verb the stand-in answers differently from the
# headers fails here rather than in the binding a bisect points it at.
if (USEARCH_BUILD_TEST AND USEARCH_BUILD_STUB)
    add_executable(usearch_test_c_stub test.c)
    usearch_setup_target(usearch_test_c_stub)
    # The engine's test reaches libm through the punned libraries; the stand-in links none of them.
    target_link_libraries(usearch_test_c_stub PRIVATE usearch_shared_stub $<$<PLATFORM_ID:Linux,FreeBSD>:m>)
    add_test(NAME usearch_test_c_stub COMMAND usearch_test_c_stub)
    set_target_properties(usearch_test_c_stub PROPERTIES ENABLE_EXPORTS ON)
endif ()
