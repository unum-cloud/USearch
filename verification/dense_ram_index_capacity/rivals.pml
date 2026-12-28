/**
 *  @file verification/dense_ram_index_capacity/rivals.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief Two claims that each fit under the ceiling, but not together: one is granted.
 *
 *  @verify pass sc
 *  @verify livelock sc settles_refusals=false retries_refusals=true: each refused claim gives its
 *      rows back and claims again while the other holds its own
 *
 *  @budget 2048
 */
#define thread_count 2
#define location_count 6
#define history_depth 26
#define chunk_limit 2
#include <dense_ram_index_capacity/protocol.pml>

byte granted;
byte finished;

proctype claimer(byte t) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, 3, first);
    atomic { granted = granted + (1 - refused); finished++ };
    (finished == 2);
    assert(granted == 1)
}

init {
    atomic {
        seed(free_entries, 2);
        seed(chunks_count, 1);
        seed(keyed_chunks(0), 1);
        seed(keyed_chunks(1), 1);
        seed(keyed_chunks(2), 1);
        run claimer(0);
        run claimer(1)
    }
}
