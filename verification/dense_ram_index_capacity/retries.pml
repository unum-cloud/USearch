/**
 *  @file verification/dense_ram_index_capacity/retries.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief Claims that lose an election are elected or served in the end.
 *
 *  @verify pass sc
 *  @verify livelock sc crossing_bids=true: only a claim that finds the counter at zero or more
 *      bids, so two that retry before the other gave its rows back never do
 *
 *  @budget 2048
 */
#define thread_count 3
#define location_count 6
#define history_depth 26
#include <dense_ram_index_capacity/protocol.pml>

proctype claimer(byte t; byte count) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    claim(t, count, first);
    assert(!refused)
}

init { atomic { run claimer(0, 1); run claimer(1, 2); run claimer(2, 2) } }
