# JeMalloc from the system, linked into the executables this project builds, never into a library it ships.
find_library(USEARCH_JEMALLOC_LIBRARY NAMES jemalloc REQUIRED)
