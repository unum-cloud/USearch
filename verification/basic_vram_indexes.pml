/**
 *  @file verification/basic_vram_indexes.pml
 *  @author Ash Vardanian
 *  @date January 1, 2027
 *  @brief The sharded GPU index of sequences, shapes and geospatial objects: batches opening shard
 *      generations beside a @c clear, or inserting beside a gather, with no gate between them.
 *
 *  From @c include/usearch/basic/vram_nvidia_indexes.hpp and @c shard_set in
 *  @c include/usearch/utilities/ram_shards.hpp . One shard per generation and one row per shard.
 *  The first shard is full, so each of two batches of one row opens a generation, or finds the
 *  other's, then claims its shard by setting the held bit, launches, drains and turns the
 *  watermark. The clearer closes every shard and seals the set, opens a generation of its own past
 *  the seal, retires the older ones and reopens what is left.
 *
 *  With @c emptying , a reshard that moved the entries out of two full shards drops the second one
 *  instead, beside one batch that may have read the count before.
 *
 *  With @c gathering , @c open_gather_ in @c include/usearch/basic/vram_nvidia_index.hpp closes,
 *  measures, copies and empties a source's shard of one row, beside a batch bringing its second.
 *
 *  - A shard has one holder from its claim to its turn; nobody reopens, retires or empties it then.
 *  - A batch claims only a shard some opener built.
 *  - A gather copies no more rows than it made room for, and every published row ends in the target
 *    or in the source, exactly once.
 *
 *  @budget 4096
 *  @verify pass sc,rc11
 *  @verify pass sc,rc11 emptying=true
 *  @verify pass sc,rc11 gathering=true
 *  @verify fail sc emptying=true lower_refuses=false: a batch reading two full shards waits to open
 *      the third, the reshard lowers the count to one, and as any other count passes for a higher
 *      one, the batch claims a third shard nobody built
 *  @verify fail sc seal_first=false: sealed after its shards closed, a set whose batch is opening a
 *      generation gets a shard nobody closed, and the clearer reopens it under the batch it runs
 *  @verify fail sc gathering=true closes_first=false: measured before it closed, a shard of one row
 *      takes a second from a batch, and the gather copies both into the room it made for one
 */
#define thread_count 3
#define shards 4
#define location_count 9
#define history_depth 9
#include <weak_memory.pml>
#include <monitor_wait.pml>

/** The words: the published shards with their two flags, each shard's claim word and watermark. */
#define shards_count 0
#define claim_word(shard) (1 + (shard))
#define last_visible_id(shard) (5 + (shard))

/** The values: the count's flags, a claim word's held bit, and the rows one shard takes. */
#define opening 8
#define sealed 16
#define counted(word) ((word) % opening)
#define held_bit 8
#define held(word) ((word) >= held_bit)
#define row_limit (1 + gathering)

/** The knobs: the headers' choices, each overridden by a @c @verify line replaying its
 *  counterexample, and the scenarios. */
#ifndef seal_first
#define seal_first true
#endif
#ifndef lower_refuses
#define lower_refuses true
#endif
#ifndef closes_first
#define closes_first true
#endif
#ifndef emptying
#define emptying false
#endif
#ifndef gathering
#define gathering false
#endif

byte holders[shards];     // batches between their claim and their turn, a ghost
bool constructed[shards]; // shards some opener built, a ghost
byte retired;             // shards retired, a prefix of the published ones
byte inserted;            // rows the batches published, a ghost
byte gathered;            // rows the gather copied into its target

/** @c open_shard_generation_under_ : the shard at @p first built by whoever takes the opening bit,
 *  under the @p seal its caller expects; @p opened is false where the seal is another one. */
inline open_generation(t, first, seal, opened) {
    do
    :: observed = first + seal;
        compare_exchange(t, shards_count, order_acquire, observed, first + seal + opening, won);
        if
        :: won ->
            // the idle shard an emptied set kept opens again
            atomic { assert(emptying || !constructed[first]); constructed[first] = true };
            store(t, last_visible_id(first), order_relaxed, 0);
            store(t, claim_word(first), order_relaxed, (seal != 0) * held_bit);
            atomic { store(t, shards_count, order_release, first + 1 + seal); wake(shards_count) };
            opened = true;
            break
        :: !won && (observed >= sealed) != (seal != 0) -> opened = false; break
        :: !won && (observed >= sealed) == (seal != 0) && counted(observed) != first ->
            opened = counted(observed) > first || !lower_refuses;
            break
        :: else -> wait_on(t, shards_count, observed, false)
        fi
    od
}

/** @c insert : a batch routed, its shard claimed, its row published. */
proctype inserter(byte t) {
    byte shard;
    int observed, first_id;
    bool won, opened;
    load(t, shards_count, order_acquire, observed);
    shard = counted(observed) - 1;
    load(t, claim_word(shard), order_acquire, observed);
    if
    :: observed % held_bit >= row_limit ->
        shard++;
        open_generation(t, shard, 0, opened);
        if
        :: !opened -> goto refused
        :: else
        fi
    :: else
    fi;
    assert(constructed[shard]);
    atomic {
        read_modify_write(t, claim_word(shard), order_acquire, first_id,
                          first_id + (1 - held(first_id)) * held_bit);
        if
        :: held(first_id) -> goto refused
        :: else
        fi
    };
    if
    :: first_id >= row_limit -> add_no_return(t, claim_word(shard), order_release, 0 - held_bit); goto refused
    :: else
    fi;
    atomic {
        add_no_return(t, claim_word(shard), order_relaxed, 1);
        assert(holders[shard] == 0);
        holders[shard]++
    };
    // the launch and its drain, while others run
    atomic {
        assert(newest_value(last_visible_id(shard)) == first_id && shard >= retired);
        store(t, last_visible_id(shard), order_release, first_id + 1);
        inserted++;
        holders[shard]--
    };
    add_no_return(t, claim_word(shard), order_release, 0 - held_bit);
refused:
    skip
}

/** Shards from @p count down to the retired ones reopened, each at its watermark. */
inline reopen_down(t, count) {
    do
    :: count == retired -> break
    :: else ->
        count--;
        load(t, last_visible_id(count), order_acquire, observed);
        atomic { assert(holders[count] == 0); store(t, claim_word(count), order_release, observed) }
    od
}

inline unseal(t) {
    atomic {
        read_modify_write(t, shards_count, order_release, observed, observed - (observed >= sealed) * sealed);
        wake(shards_count)
    }
}

/** @c clear : the set closed, a generation opened past the seal, the older ones retired, and the
 *  set reopened. */
proctype clearer(byte t) {
    byte shard, count;
    int observed;
    bool won, opened;
    if
    :: seal_first ->
        atomic {
            read_modify_write(t, shards_count, order_acquire, observed,
                              observed + (observed < sealed) * sealed);
            wake(shards_count)
        };
        // an opener's store of the count drops the flag again
        if
        :: observed >= opening -> goto refused
        :: else
        fi
    :: else
    fi;
    load(t, shards_count, order_acquire, observed);
    count = counted(observed);
    do
    :: shard == count -> break
    :: else ->
        read_modify_write(t, claim_word(shard), order_acquire, observed,
                          observed + (1 - held(observed)) * held_bit);
        if
        :: held(observed) ->
            reopen_down(t, shard);
            if
            :: seal_first -> unseal(t)
            :: else
            fi;
            goto refused
        :: else -> shard++
        fi
    od;
    if
    :: !seal_first ->
        atomic {
            read_modify_write(t, shards_count, order_relaxed, observed,
                              observed + (observed < sealed) * sealed);
            wake(shards_count)
        }
    :: else
    fi;
    load(t, shards_count, order_acquire, observed);
    shard = counted(observed);
    open_generation(t, shard, sealed, opened);
    if
    :: opened ->
        load(t, shards_count, order_acquire, observed);
        shard = counted(observed) - 1;
        do
        :: retired == shard -> break
        :: else ->
            atomic {
                assert(holders[retired] == 0);
                store(t, last_visible_id(retired), order_release, 0);
                retired++
            }
        od
    :: else
    fi;
    load(t, shards_count, order_acquire, observed);
    count = counted(observed);
    reopen_down(t, count);
    unseal(t);
refused:
    skip
}

/** @c forget_moved_entries after a gather emptied the two shards: the set closed, unless a batch
 *  holds a shard, its count lowered to the first one where no batch published since, and then
 *  every counted shard reopened. */
proctype emptier(byte t) {
    byte shard, count;
    int observed;
    atomic {
        read_modify_write(t, shards_count, order_acquire, observed, observed + (observed < opening) * sealed);
        wake(shards_count)
    };
    if
    :: observed >= opening -> goto refused
    :: else
    fi;
    count = counted(observed);
    do
    :: shard == count -> break
    :: else ->
        read_modify_write(t, claim_word(shard), order_acquire, observed,
                          observed + (1 - held(observed)) * held_bit);
        if
        :: held(observed) -> reopen_down(t, shard); unseal(t); goto refused
        :: else -> shard++
        fi
    od;
    store(t, last_visible_id(0), order_release, 0);
    store(t, last_visible_id(1), order_release, 0);
    observed = 0;
    if
    :: count > 2 -> load(t, last_visible_id(2), order_acquire, observed)
    :: else
    fi;
    if
    :: observed == 0 -> store(t, shards_count, order_release, 1 + sealed); count = 1
    :: else
    fi;
    reopen_down(t, count);
    unseal(t);
refused:
    skip
}

/** @c open_gather_ of a source's one shard: closed, unless a batch holds it, and measured, its rows
 *  copied into the room made for that measure, then emptied by @c forget_ and reopened. */
proctype gatherer(byte t) {
    byte count = 1;
    int observed, room;
    if
    :: !closes_first -> load(t, last_visible_id(0), order_acquire, room)
    :: else
    fi;
    read_modify_write(t, claim_word(0), order_acquire, observed, observed + (1 - held(observed)) * held_bit);
    if
    :: held(observed) -> goto refused
    :: else
    fi;
    if
    :: closes_first -> load(t, last_visible_id(0), order_acquire, room)
    :: else
    fi;
    load(t, last_visible_id(0), order_acquire, gathered);
    assert(gathered <= room);
    atomic { assert(holders[0] == 0); store(t, last_visible_id(0), order_release, 0) };
    store(t, claim_word(0), order_relaxed, held_bit);
    reopen_down(t, count);
refused:
    skip
}

init {
    atomic {
        seed(shards_count, 1 + emptying);
        seed(claim_word(0), 1);
        seed(last_visible_id(0), 1);
        constructed[0] = true;
        if
        :: emptying ->
            seed(claim_word(1), 1);
            seed(last_visible_id(1), 1);
            constructed[1] = true;
            run inserter(0);
            run emptier(1)
        :: gathering ->
            run inserter(0);
            run gatherer(1);
            _nr_pr == 1;
            assert(gathered + newest_value(last_visible_id(0)) == 1 + inserted)
        :: else ->
            run inserter(0);
            run inserter(1);
            run clearer(2)
        fi
    }
}
