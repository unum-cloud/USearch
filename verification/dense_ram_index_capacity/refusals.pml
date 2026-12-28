/**
 *  @file verification/dense_ram_index_capacity/refusals.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief A growth refused after its first chunk, beside a claim that fit before it.
 *
 *  @verify pass sc,rc11,far retry_limit=1
 *  @verify fail rc11 retry_limit=1 take_order=order_acquire: thread 0 is pushed into a chunk
 *      nothing on the dispenser released to it
 *  @verify fail rc11 retry_limit=1 return_order=order_relaxed: the next grower reads stale chunks
 *
 *  @budget 24576
 */
#define thread_count 3
#define location_count 4
#define history_depth 32
#define chunk_limit 2
#define keyed_columns 1
#include <dense_ram_index_capacity/protocol.pml>

proctype claimer(byte t; byte count) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, count, first)
}

init {
    atomic {
        seed(free_entries, rows_per_chunk);
        seed(chunks_count, 1);
        seed(keyed_chunks(0), 1);
        run claimer(0, 2);
        run claimer(1, 4);
        run claimer(2, 1)
    }
}
