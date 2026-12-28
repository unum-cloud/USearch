/**
 *  @file verification/dense_ram_index_capacity/growth.pml
 *  @author Ash Vardanian
 *  @date October 10, 2026
 *  @brief A grower elected by the held bit beside a claimer that fits.
 *
 *  @verify pass sc,rc11,far
 *  @verify fail sc keyed_cover=false: a claimer's rows lie past the chunks of the key column
 *  @verify fail far deflation_order=order_relaxed: the subtract is in flight as the release arrives
 *
 *  @budget 2048
 */
#define thread_count 2
#define location_count 6
#define history_depth 14
#include <dense_ram_index_capacity/protocol.pml>

proctype grower(byte t) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, 2, first);
    release_capacity(t, 2);
    landed(t)
}

proctype claimer(byte t) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, 1, first)
}

init { atomic { run grower(0); run claimer(1) } }
