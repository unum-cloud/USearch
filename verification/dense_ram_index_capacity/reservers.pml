/**
 *  @file verification/dense_ram_index_capacity/reservers.pml
 *  @author Ash Vardanian
 *  @date October 10, 2026
 *  @brief Two reservations up to the ceiling beside a claim that fits under it: neither overflows.
 *
 *  @verify pass sc,rc11,far
 *  @verify fail rc11 return_order=order_relaxed: the second reserver reads a stale chunk count
 *
 *  @budget 2048
 */
#define thread_count 3
#define location_count 6
#define history_depth 26
#define chunk_limit 1
#include <dense_ram_index_capacity/protocol.pml>

proctype reserver(byte t) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    reserve(t, rows_per_chunk);
    assert(!refused)
}

proctype claimer(byte t) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, 1, first);
    assert(!refused)
}

init { atomic { run reserver(0); run reserver(1); run claimer(2) } }
