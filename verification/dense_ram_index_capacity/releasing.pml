/**
 *  @file verification/dense_ram_index_capacity/releasing.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief A claim waiting for rows a peer is giving back under a full ceiling.
 *
 *  @verify pass sc,rc11,far
 *  @verify pass sc,rc11,far chunk_limit=2
 *  @verify stuck sc release_waits=true: the grower and the releaser wait for each other
 *
 *  @budget 2048
 */
#define thread_count 3
#define location_count 6
#define history_depth 26
#ifndef chunk_limit
#define chunk_limit 1
#endif
#include <dense_ram_index_capacity/protocol.pml>

proctype holder(byte t) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    release_capacity(t, 2);
    landed(t)
}

proctype claimer(byte t) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, 1, first)
}

init {
    atomic {
        seed(last_allocated_id, 2);
        seed(chunks_count, 1);
        seed(keyed_chunks(0), 1);
        seed(keyed_chunks(1), 1);
        seed(keyed_chunks(2), 1);
        run holder(0);
        run claimer(1);
        run claimer(2)
    }
}
