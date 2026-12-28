/**
 *  @file verification/dense_ram_index_capacity/crowd.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief Four claimers of a row each, two of them releasing theirs.
 *
 *  @verify pass sc
 *  @verify pass sc chunk_limit=1
 *  @verify pass sc allocation_failures=1
 *  @verify fail sc held_elects=false: the crossing alone elects
 *
 *  @budget 4096
 */
#define thread_count 4
#define location_count 6
#define history_depth 26
#include <dense_ram_index_capacity/protocol.pml>

proctype claimer(byte t; bool releases_rows) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, 1, first);
    if
    :: !refused && releases_rows -> release_capacity(t, 1)
    :: else
    fi
}

init { atomic { run claimer(0, true); run claimer(1, true); run claimer(2, false); run claimer(3, false) } }
