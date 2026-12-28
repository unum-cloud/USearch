/**
 *  @file verification/dense_ram_index_capacity/protocol.pml
 *  @author Ash Vardanian
 *  @date October 10, 2026
 *  @brief Storage capacity in the dense index: every index grows on demand, and `create_next_chunk`
 *      adds chunks until the deficit is covered.
 *
 *  Taken from @c free_entries in the utilities and the dense index's header. A claim is one
 *  subtract on the word. A claimer short of rows sets the word's top bit; the one that finds it
 *  clear grows, and the others give their rows back, wait for the bit to clear, and claim again.
 *  @c reserve holds the same bit, and @c release_capacity returns rows no ID was dispensed against.
 *
 *  - The election, one thread growing at a time.
 *  - Existence, the rows a claim returns lying inside the chunks the claimer can see, in every
 *    column: the rows, the key column, and the map's control bytes and slots at seat = node.
 */
#include <weak_memory.pml>

/** The words, by the index member each stands for; @c keyed_ covers three columns of its own, its
 *  key column and its map's control bytes and slots, each its own directory. */
#define free_entries 0
#define last_allocated_id 1
#define chunks_count 2
#define keyed_chunks(column) (3 + (column))
#ifndef keyed_columns
#define keyed_columns 3
#endif

/** The values: the rows one chunk adds, and the held bit, above every count. The count is signed
 *  around zero here, where silicon keeps it 2^62 above so that it never borrows from the bit. */
#define rows_per_chunk 2
#define held_bit 1024
#define held(word) ((word) > held_bit / 2)
#define rows_in(word) ((word) - held(word) * held_bit)

/** The knobs: the header's choices, each overridden by a verify line that replays its
 *  counterexample. */
#ifndef held_elects
#define held_elects true
#endif
#ifndef bounds_deficit
#define bounds_deficit true
#endif
#ifndef settles_refusals
#define settles_refusals true
#endif
#ifndef retries_refusals
#define retries_refusals false
#endif
#ifndef release_waits
#define release_waits false
#endif
#ifndef crossing_bids
#define crossing_bids false
#endif
#ifndef take_order
#define take_order order_acq_rel
#endif
#ifndef deflation_order
#define deflation_order order_release
#endif
#ifndef return_order
#define return_order order_release
#endif
#ifndef retry_limit
#define retry_limit 0
#endif
#ifndef chunk_limit
#define chunk_limit 4
#endif
#ifndef allocation_failures
#define allocation_failures 0
#endif
#ifndef keyed_cover
#define keyed_cover true
#endif

byte growing; // threads inside `create_next_chunk`
byte failed;  // allocations refused so far
byte retried; // claims given up, counted only under a @c retry_limit

/*  The inlines below name their callers' locals: `whole`, `seen_word`, `seen_chunks`, `added`,
 *  `elected`, `refused` and `column`. A local an inline declares costs a step on every run. */

/** The rows from @p first to <tt>first + count</tt>, inside every column's chunks the claimer sees. */
inline check_covered(t, first, count) {
    load(t, chunks_count, order_relaxed, seen_chunks);
    assert(first + count <= seen_chunks * rows_per_chunk);
    column = 0;
    do
    :: column == keyed_columns -> break
    :: else ->
        load(t, keyed_chunks(column), order_relaxed, seen_chunks);
        assert(first + count <= seen_chunks * rows_per_chunk);
        column++
    od
}

/** @c release_capacity: the deflation, then the rows. Under @c release_waits the add applies only
 *  on a counter that is not negative, and the guard stands in for the wait while it is. */
inline release_capacity(t, count) {
    add_no_return(t, last_allocated_id, deflation_order, 0 - count);
    if
    :: release_waits ->
        do
        :: (rows_in(newest_value(free_entries)) >= 0);
            read_modify_write_if(t, free_entries, order_release, rows_in(whole) >= 0, whole, whole + count);
            if :: rows_in(whole) >= 0 -> break :: else fi
        od
    :: else -> add_no_return(t, free_entries, order_release, count)
    fi;
    whole = 0
}

/** @c create_next_chunk: chunks added until @p deficit is covered, or the ceiling or an allocation
 *  refuses it. */
inline add_chunks(t, deficit) {
    growing++;
    assert(growing == 1);
    load(t, chunks_count, order_relaxed, seen_chunks);
    assert(seen_chunks == newest_value(chunks_count)); // a stale count adds a chunk twice
    added = 0;
    do
    :: added >= deficit -> break
    :: added < deficit && (seen_chunks == chunk_limit || failed < allocation_failures) ->
        failed = (seen_chunks == chunk_limit -> failed : failed + 1);
        refused = true;
        break
    :: added < deficit && seen_chunks < chunk_limit ->
        added = added + rows_per_chunk;
        seen_chunks++
    od;
    store(t, chunks_count, order_relaxed, seen_chunks);
    if
    :: keyed_cover ->
        column = 0;
        do
        :: column == keyed_columns -> break
        :: else -> store(t, keyed_chunks(column), order_relaxed, seen_chunks); column++
        od
    :: else
    fi;
    growing--
}

/** The held bit set, whether it was already or not; @p seen_word is the word before. */
inline set_held(t, seen_word) {
    read_modify_write(t, free_entries, order_acquire, seen_word, seen_word + (1 - held(seen_word)) * held_bit)
}

/** @c claim_capacity: the subtract, then the fit, or the bit, which the one that finds it clear
 *  holds while it grows. A loser gives its rows back and waits for the bit to clear. It leaves
 *  @c refused set where a growth was refused. */
inline claim(t, count, first) {
    refused = false;
    do
    :: read_modify_write(t, free_entries, order_acquire, seen_word, seen_word - count);
        if
        :: rows_in(seen_word) >= count -> atomic { seen_word = 0; break }
        :: else ->
            elected = false;
            if
            :: !held_elects -> elected = (rows_in(seen_word) >= 0)
            :: held_elects && (!crossing_bids || rows_in(seen_word) >= 0) ->
                set_held(t, seen_word);
                atomic { elected = !held(seen_word); seen_word = 0 }
            :: else
            fi;
            if
            :: elected ->
                // what the count lacks includes peers' rows, and this claim lacks its own at most
                load(t, free_entries, order_acquire, whole);
                whole = (rows_in(whole) < 0 -> 0 - rows_in(whole) : 0);
                whole = (bounds_deficit && whole > count -> 0 + count : whole);
                add_chunks(t, whole);
                // Refused beside rows in flight: under the bit every peer gives its own back or
                // takes them, so the count ends at zero or more, or the take past the last chunk.
                do
                :: !refused || !settles_refusals -> break
                :: refused && settles_refusals &&
                   (rows_in(newest_value(free_entries)) + added >= 0 ||
                    newest_value(last_allocated_id) + count > seen_chunks * rows_per_chunk) ->
                    load(t, free_entries, order_acquire, whole);
                    if
                    :: rows_in(whole) + added >= 0 -> refused = false
                    :: else ->
                        load(t, last_allocated_id, order_acquire, whole);
                        if :: whole + count > seen_chunks * rows_per_chunk -> break :: else fi
                    fi
                od;
                atomic { whole = 0; elected = false; seen_word = 0 };
                add_no_return(t, free_entries, return_order, added + refused * count - held_elects * held_bit);
                if
                :: refused && retries_refusals && newest_value(last_allocated_id) + count <= seen_chunks * rows_per_chunk ->
                    atomic { refused = false; added = 0; seen_chunks = 0 }
                :: else -> atomic { added = 0; seen_chunks = 0 }; break
                fi
            :: else ->
                atomic { add_no_return(t, free_entries, order_release, count); seen_word = 0 };
                (held_elects -> !held(newest_value(free_entries)) : newest_value(free_entries) >= 0);
                if
                :: retry_limit && retried == retry_limit -> refused = true; break
                :: retry_limit && retried < retry_limit -> retried++
                :: else
                fi
            fi
        fi
    od;
    // The take publishes the chunks its claim saw to a claimer that fit before them and is pushed
    // into them, so every take releases.
    if
    :: !refused ->
        read_modify_write(t, last_allocated_id, take_order, first, first + count);
        check_covered(t, first, count)
    :: else
    fi;
    // Left as they are, they would tell apart states that behave alike.
    atomic { seen_word = 0; seen_chunks = 0; added = 0; column = 0; elected = false }
}

/** @c reserve: the same bit with no claim under it, so it holds no rows a peer could miss. */
inline reserve(t, rows) {
    refused = false;
    do
    :: set_held(t, seen_word);
        if
        :: !held(seen_word) -> break
        :: else -> (!held(newest_value(free_entries)))
        fi
    od;
    load(t, chunks_count, order_relaxed, seen_chunks);
    whole = seen_chunks * rows_per_chunk;
    add_chunks(t, rows - whole);
    add_no_return(t, free_entries, return_order, added - held_bit);
    assert(refused || whole + added >= rows);
    atomic { seen_word = 0; seen_chunks = 0; added = 0; column = 0; whole = 0 }
}
