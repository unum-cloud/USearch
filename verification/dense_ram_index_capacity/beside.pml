/**
 *  @file verification/dense_ram_index_capacity/beside.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief Two claims that fit, beside one that never can under the ceiling.
 *
 *  @verify pass sc
 *  @verify fail sc settles_refusals=false: the big claim is still in flight, and the small one is
 *      refused with its rows free
 *
 *  @budget 2048
 */
#define thread_count 3
#define location_count 6
#define history_depth 26
#define chunk_limit 2
#include <dense_ram_index_capacity/protocol.pml>

proctype claimer(byte t; byte count; bool fits) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, count, first);
    assert(!refused || !fits)
}

init {
    atomic {
        seed(free_entries, 3);
        seed(last_allocated_id, 1);
        seed(chunks_count, 2);
        seed(keyed_chunks(0), 2);
        seed(keyed_chunks(1), 2);
        seed(keyed_chunks(2), 2);
        run claimer(0, 4, false);
        run claimer(1, 1, true);
        run claimer(2, 1, true)
    }
}
