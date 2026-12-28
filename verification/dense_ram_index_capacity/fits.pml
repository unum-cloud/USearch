/**
 *  @file verification/dense_ram_index_capacity/fits.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief Claims that fit under the ceiling together are never refused.
 *
 *  @verify pass sc
 *
 *  @budget 2048
 */
#define thread_count 3
#define location_count 6
#define history_depth 26
#define chunk_limit 3
#include <dense_ram_index_capacity/protocol.pml>

proctype claimer(byte t; byte claims; byte count) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    do
    :: claims == 0 -> break
    :: else -> claim(t, count, first); assert(!refused); claims--
    od
}

init { atomic { run claimer(0, 2, 1); run claimer(1, 1, 1); run claimer(2, 1, 3) } }
