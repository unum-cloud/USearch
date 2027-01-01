/**
 *  @file verification/basic_ram_index_batches/sharded.pml
 *  @author Ash Vardanian
 *  @date October 29, 2026
 *  @brief A basic batch across two shards reaches counts and radius searches whole, even crossed.
 *
 *  @c basic::ram_indexes::plan_insert and @c insert_plan_t::finish from
 *  @c include/usearch/basic/ram_indexes.hpp . Each batch dispenses a range of two rows on each
 *  shard, a shard at a time with no lock across them, so two batches can take opposite turn orders
 *  on the two shards. It then places its rows round-robin over the shards, and a short walk waits,
 *  in @c place_ , until the rows its own batch dispensed ahead are wired. @c finish opens the
 *  commit sequence word, takes each shard's turn in placement order, filing its key in that
 *  shard's map inside the turn, then closes the word. The looker counts the first batch's key as
 *  @c count does, under @c read_until_settled .
 *
 *  Under @c searching_radius , a radius search runs in the looker's place, as @c within from
 *  @c src/geospatial_specializations.cuh . Each batch holds an accurate entry on the first shard
 *  and an inaccurate one on the second, which only a wider reach finds, so its insert raises the
 *  largest deviation stored, relaxed, before @c finish . The search snapshots both watermarks, then
 *  reads that deviation, relaxed, and returns the entries below the watermarks within its reach.
 *
 *  - No batch waits forever, crossed or not.
 *  - A count the looker accepts holds the first batch's key on both shards or on neither.
 *  - A radius search returns the first batch's entries on both shards or on neither.
 *
 *  @verify pass sc,rc11
 *  @verify pass sc,rc11 searching_radius=true
 *  @verify stuck sc await_every_turn=true: awaiting both turns before filing, as the dense sharded index
 *      does under its dispensing mutex, each crossed batch waits for a turn only the other's store
 *      gives
 *  @verify stuck sc wait_across_batches=true: a walk waiting for every row ahead on its shard, two
 *      crossed batches each wait for a row the other places only later
 *  @verify fail sc,rc11 sequence=false: without it, the looker probes one shard before the batch's
 *      turn and the other after, and counts its key on one shard alone
 *  @verify fail sc,rc11 searching_radius=true snapshot_first=false: the search reads the deviation,
 *      then the batch raises it and publishes, and the snapshot holds the batch whole, but the
 *      search reaches its accurate entry alone
 *  @verify fail sc,rc11 searching_radius=true raise_first=false: the batch publishes, and before it
 *      raises the deviation, a search finds it whole but reaches its accurate entry alone
 */
#define thread_count 3
#define location_count 8
#define history_depth 5
#define shards 2
#define batches 2
#include <weak_memory.pml>
#include <watermark_turn.pml>

/** The words, by the index member each stands for: the set's @c commit_sequence_ , then each
 *  shard's watermark and its map's seat per node, which the one writer of its turn files, then the
 *  largest deviation, which the geospatial index keeps. */
#define sequence_word 0
#define last_visible_id(shard) (1 + (shard))
#define seat(shard, id) (3 + (shard) * batches + (id))
#define largest_deviation_metres 7

/** The values: a seat holds nothing yet or the key of the batch that filed it; the counted sequence
 *  word's low part, below @c sequence_unit , counts the commits in flight; an entry deviates by its
 *  shard's position, so a batch's largest deviation is the last shard's. */
#define empty 0
#define key_of(batch) (1 + (batch))
#define sequence_unit 4
#define deviation_on(shard) (shard)
#define batch_deviation deviation_on(shards - 1)

// The knobs: the header's choices, each overridden by a `@verify` line that replays its counterexample.
#ifndef await_every_turn
#define await_every_turn false
#endif
#ifndef sequence
#define sequence true
#endif
#ifndef wait_across_batches
#define wait_across_batches false
#endif
#ifndef searching_radius
#define searching_radius false
#endif
#ifndef snapshot_first
#define snapshot_first true
#endif
#ifndef raise_first
#define raise_first true
#endif

byte dispensed[shards];          // each shard's `next_dispensed_id_`, a ghost, since no reader loads it
byte parts[batches * shards];    // the ID each batch dispensed on each shard
#define part(batch, shard) parts[(batch) * shards + (shard)]

/** The rows a range holds, and whether each is wired, a ghost: the walks' acquire of @c wired_k is
 *  the concern of @c protocol.pml . */
#define range_rows 2
bool wired_rows[batches * shards * range_rows];
#define wired_row(shard, range, row) wired_rows[((shard) * batches + (range)) * range_rows + (row)]

/** The walk's wait in @c place_ for every row dispensed ahead of @p row of the batch's range on
 *  @p shard , or only for the range's own. */
inline await_rows_ahead(t, shard, row) {
    if
    :: wait_across_batches && part(t, shard) != 0 ->
        (wired_row(shard, 0, 0) && wired_row(shard, 0, 1))
    :: else
    fi;
    if
    :: row != 0 -> wired_row(shard, part(t, shard), 0)
    :: else
    fi
}

/** @c raise_to of the largest deviation, skipped when the load already finds the batch's own. */
inline raise_deviation(t, deviation) {
    load(t, largest_deviation_metres, order_relaxed, deviation);
    if
    :: deviation < batch_deviation ->
        read_modify_write(t, largest_deviation_metres, order_relaxed, deviation, batch_deviation)
    :: else
    fi
}

/** One batch: a dispense per shard, its rows placed over the shards in turn, then @c finish , the
 *  bracket around every turn, where the holder files the shard's key between the wait and the
 *  release of the watermark. */
proctype committer(byte t) {
    byte shard, row;
    int opened, watermark, deviation;
    for (shard : 0 .. shards - 1) {
        atomic { part(t, shard) = dispensed[shard]; dispensed[shard]++ }
    };
    for (row : 0 .. range_rows - 1) {
        for (shard : 0 .. shards - 1) {
            await_rows_ahead(t, shard, row);
            wired_row(shard, part(t, shard), row) = true
        }
    };
    if
    :: searching_radius && raise_first -> raise_deviation(t, deviation)
    :: else
    fi;
    if
    :: sequence -> read_modify_write(t, sequence_word, order_release, opened, opened + 1)
    :: else
    fi;
    if
    :: await_every_turn ->
        for (shard : 0 .. shards - 1) { await_turn(t, last_visible_id(shard), part(t, shard), watermark) };
        for (shard : 0 .. shards - 1) {
            store(t, seat(shard, part(t, shard)), order_release, key_of(t));
            end_turn(t, last_visible_id(shard), order_release, part(t, shard) + 1)
        }
    :: else ->
        for (shard : 0 .. shards - 1) {
            await_turn(t, last_visible_id(shard), part(t, shard), watermark);
            store(t, seat(shard, part(t, shard)), order_release, key_of(t));
            end_turn(t, last_visible_id(shard), order_release, part(t, shard) + 1)
        }
    fi;
    if
    :: sequence -> read_modify_write(t, sequence_word, order_release, opened, opened + sequence_unit - 1)
    :: else
    fi;
    if
    :: searching_radius && !raise_first -> raise_deviation(t, deviation)
    :: else
    fi
}

// `count` of the first batch's key: `read_until_settled`'s commit loop around each shard's `count`,
// which acquires the watermark, then every seat, and keeps a hit only below the watermark; no window
// opens here, so its epoch loop is left out
proctype looker(byte t) {
    byte shard, id;
    int before, after, watermark, seen, found;
retry:
    found = 0;
    load(t, sequence_word, order_acquire, before);
    if
    :: sequence && before % sequence_unit != 0 ->
        (newest_value(sequence_word) % sequence_unit == 0);
        goto retry
    :: else
    fi;
    for (shard : 0 .. shards - 1) {
        load(t, last_visible_id(shard), order_acquire, watermark);
        for (id : 0 .. batches - 1) {
            load(t, seat(shard, id), order_acquire, seen);
            if
            :: seen == key_of(0) && id < watermark -> found++
            :: else
            fi
        }
    };
    load(t, sequence_word, order_relaxed, after);
    if
    :: sequence && after != before -> goto retry
    :: else
    fi;
    assert(found == 0 || found == shards)
}

/** A radius search: @c snapshot of both watermarks in the loop of @c read_committed , the largest
 *  deviation read past it, then the first batch's entries below the watermarks and within reach,
 *  each read relaxed, as a plain value its shard's watermark published. */
proctype searcher(byte t) {
    byte shard, id;
    int before, after, watermarks[shards], deviation, seen, found;
    if
    :: !snapshot_first -> load(t, largest_deviation_metres, order_relaxed, deviation)
    :: else
    fi;
retry:
    load(t, sequence_word, order_acquire, before);
    if
    :: sequence && before % sequence_unit != 0 ->
        (newest_value(sequence_word) % sequence_unit == 0);
        goto retry
    :: else
    fi;
    for (shard : 0 .. shards - 1) {
        load(t, last_visible_id(shard), order_acquire, watermarks[shard])
    };
    load(t, sequence_word, order_relaxed, after);
    if
    :: sequence && after != before -> goto retry
    :: else
    fi;
    if
    :: snapshot_first -> load(t, largest_deviation_metres, order_relaxed, deviation)
    :: else
    fi;
    for (shard : 0 .. shards - 1) {
        for (id : 0 .. batches - 1) {
            load(t, seat(shard, id), order_relaxed, seen);
            if
            :: seen == key_of(0) && id < watermarks[shard] && deviation_on(shard) <= deviation -> found++
            :: else
            fi
        }
    };
    assert(found == 0 || found == shards)
}

init {
    atomic {
        run committer(0);
        run committer(1);
        if
        :: searching_radius -> run searcher(2)
        :: else -> run looker(2)
        fi
    }
}
