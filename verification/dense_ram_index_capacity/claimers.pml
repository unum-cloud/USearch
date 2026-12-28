/**
 *  @file verification/dense_ram_index_capacity/claimers.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief Three claimers, enough for one to give rows back while another grows and a third claims.
 *
 *  @verify pass sc
 *  @verify pass sc chunk_limit=1
 *  @verify pass sc allocation_failures=1
 *  @verify pass rc11,far claims_once=true
 *  @verify pass rc11 claims_once=true allocation_failures=1
 *  @verify fail sc,rc11 claims_once=true held_elects=false: the crossing alone elects, and a revert
 *      lifts the counter across zero in a growth
 *
 *  @budget 24576
 */
#define thread_count 3
#define location_count 4
#define history_depth 26
#define keyed_columns 1
#include <dense_ram_index_capacity/protocol.pml>

/** Whether thread 0 claims once, as the others do, and every claim keeps its row. */
#ifndef claims_once
#define claims_once false
#endif

proctype claimer(byte t; byte claims) {
    byte column;
    int first, whole, seen_word, seen_chunks, added;
    bool elected, refused;
    do
    :: claims == 0 -> break
    :: else ->
        claim(t, 1, first);
        if
        :: refused
        :: !refused
        :: !refused && !claims_once -> release_capacity(t, 1)
        fi;
        claims--
    od
}

init { atomic { run claimer(0, (claims_once -> 1 : 2)); run claimer(1, 1); run claimer(2, 1) } }
