/**
 *  @file verification/arena_lifetime.pml
 *  @author Ash Vardanian
 *  @date November 26, 2026
 *  @brief Spin model of an arena's lifetime, one file in every engine: calls taking it, exports of
 *      its outputs, its closes and free, and the close and free of its executor.
 *
 *  A call takes the arena's holder, re-reads the export count, takes the executor's claim, and its
 *  body, unless its checks refuse, rewinds the arena, which advances the generation once, and
 *  writes outputs tagged with that generation. An export raises the count, then reads the holder.
 *  A call's end lets the arena and the claim go, publishes the outcome, then leaves the handles.
 *
 *  The @c calls scenario races two calls, a binding's stamped copy, an exporter, and the frees in
 *  the order the caller keeps: the arena once every export closed, then its executor, which may
 *  close before the arena's free. Where the arena is the executor's child, its pool and devices are
 *  released once, by the close when no arena is left or by the last arena's free after it.
 *
 *  The @c closing scenario races one call, two closes of its arena, an export, and an owner that
 *  frees what the call borrowed once its outcome is final, then the arena. A close holds the arena
 *  until its memory is gone and refuses while an export is open; the closer then retries. A call
 *  naming a reshard's lists reads the caller's arrays to leave the handles in them, so it leaves
 *  every handle before it publishes, and only that call may still read deferred after a close.
 *  Under @c sealed_claim the holder has a third value a close seals it with, and the calls inside
 *  are counted apart, as UStore spells both.
 *
 *  - No call writes while an export holds, and no export holds while a call may write.
 *  - A copy whose check passed reads outputs of its stamp: never falsely current.
 *  - A call refused at its take, at its claims, by the pool or by its body's own checks, all before
 *    the rewind, never advances; one that lands outputs advances once, as would one failing later.
 *  - Freed in that order, the arena frees nothing a call writes, and nothing touches the executor
 *    after its free.
 *  - No call drives the executor's pool and devices after their release.
 *  - A close that succeeds returns once the memory is gone, whichever close released it, and once
 *    the outcome of every call that was inside is final.
 *  - The memory is released once, under no export, and a refused close leaves it as it was.
 *  - Nothing reads a caller's array after the outcome is final, or the arena after its free.
 *
 *  @budget 6144
 *  @verify pass sc,rc11
 *  @verify pass sc,rc11 arena_is_child=false
 *  @verify fail rc11 handshake_fence=false: the take and the export count reorder past the reads
 *      after them, so a call rewinds outputs an export holds open
 *  @verify fail sc copy_bracket=false: a copy checks the generation, then a call takes the arena
 *      and rewinds it before the copy, which reads the next call's outputs as current
 *  @verify fail sc bump_site=at_take: advanced at the take, a call the export count refuses has
 *      advanced the generation anyway
 *  @verify fail sc bump_site=after_claims: advanced before the body ran, a call its body refuses
 *      has made the previous outputs read as stale
 *  @verify fail sc release_claim=false: the last arena's free releases a closed executor while a
 *      call on another arena still holds its claim and drives its pool
 *  @verify pass sc,rc11 scenario=closing
 *  @verify pass sc,rc11 scenario=closing enters_first=true
 *  @verify pass sc,rc11 scenario=closing names_lists=true
 *  @verify pass sc,rc11 scenario=closing sealed_claim=true
 *  @verify fail sc scenario=closing publish_last=true: a call that leaves its handles before it
 *      publishes lets a close return while its outcome still reads deferred
 *  @verify fail sc scenario=closing names_lists=true lists_left_last=true: the owner frees a
 *      reshard's arrays once the outcome is final, and the call then reads them to leave the
 *      handles they list
 *  @verify fail sc scenario=closing hold_to_the_end=false: a close that drops the holder before the
 *      memory is released lets a second close return while the first still releases it
 *  @verify fail sc scenario=closing sealed_claim=true hold_to_the_end=false: sealed before the
 *      release, the claim tells a second close that the memory is already gone
 *  @verify fail sc scenario=closing closed_before_exports=false: a second close reads the count an
 *      export raised only to back out, and refuses an arena whose memory is already gone
 *  @verify fail sc scenario=closing export_reads_hold_first=false: an export that reads the arena
 *      open, then the holder a finished close let go, reads released memory
 *  @verify fail sc scenario=closing sealed_claim=true export_reads_hold_first=false: an export that
 *      looks for a close before it counts, then only for a held claim, opens on a sealed one
 *  @verify fail rc11 scenario=closing handshake_fence=false: the close's take and the export's
 *      count reorder past the reads after them, so the close releases memory an export reads
 */

/** The scenarios: calls beside the frees, or closes beside one call. */
#define calls 0
#define closing 1
#ifndef scenario
#define scenario calls
#endif
#if scenario != calls && scenario != closing
#error "scenario is calls or closing"
#endif

#define thread_count 5
#if scenario == closing
#define location_count 5
#define history_depth 16
#else
#define location_count 7
#define history_depth 12
#endif
#include <weak_memory.pml>
#include <monitor_wait.pml>

/** The words of both scenarios: the arena's holder, zero when free and one when held, its export
 *  count, the calls naming it, which carry its closed bit, and the word standing in for every
 *  sequentially consistent pair. */
#define holder 0
#define exports 1
#define named_calls 2
#define fences 3

/** The words of one scenario: the arena's generation and outputs and the executor's claim, or the
 *  call's outcome. */
#define generation 4
#define outputs 5
#define holding 6
#define status 4

/** The roles' threads: the pool thread serving the owner's deferred call, the binding, the
 *  exporter, which then calls on another arena, the owner of the arena, and the thread closing
 *  and freeing the executor. */
#define pool_thread 0
#define binding_thread 1
#define exporter_thread 2
#define owner_thread 3
#define executor_thread 4

/** The calls: the owner's, deferred to the pool, and the binding's, run on its own thread. */
#define owner_call 0
#define binding_call 1

/** How a call was submitted: refused at its take or at one of its claims, or admitted. */
#define refused 0
#define admitted 1

/** The values of @c bump_site: a call advances the generation as its body rewinds the arena, once
 *  it took both claims, or right at its take. */
#define at_rewind 0
#define after_claims 1
#define at_take 2

/** The knobs: the engines' choices, each overridden by a <tt>@verify</tt> line. */
#ifndef handshake_fence
#define handshake_fence true
#endif
#ifndef copy_bracket
#define copy_bracket true
#endif
#ifndef bump_site
#define bump_site at_rewind
#endif
#if bump_site != at_rewind && bump_site != after_claims && bump_site != at_take
#error "bump_site is at_rewind, after_claims or at_take"
#endif
#ifndef release_claim
#define release_claim true
#endif
#ifndef arena_is_child
#define arena_is_child true
#endif
#ifndef sealed_claim
#define sealed_claim false
#endif
#ifndef enters_first
#define enters_first false
#endif
#ifndef names_lists
#define names_lists false
#endif
#ifndef publish_last
#define publish_last false
#endif
#ifndef lists_left_last
#define lists_left_last false
#endif
#ifndef hold_to_the_end
#define hold_to_the_end true
#endif
#ifndef closed_before_exports
#define closed_before_exports true
#endif
#ifndef export_reads_hold_first
#define export_reads_hold_first true
#endif

hidden int fenced; // scratch: the value a fence's stand-in read

/** A sequentially consistent pair's fence: an acquire-release read-modify-write of @c fences, so of
 *  two such pairs the later one reads everything before the earlier one's fence. */
inline fence_seq_cst(t) {
    if
    :: handshake_fence -> read_modify_write(t, fences, order_acq_rel, fenced, 0)
    :: else
    fi
}

#if scenario == calls

byte advances[2];      // generations each call advanced
byte tag[2];           // the generation each call advanced to, which its outputs carry
bool passed[2];        // the call holds the arena and read no export
byte rewinding;        // calls that passed and have not let the arena go
byte exporting;        // exports that read the arena free and are not closed
byte dispatched;       // the owner's call: 0 until submitted, 1 dispatched, 2 not
bool binding_done;     // the binding dropped its result, as its reference to the arena
bool exporter_done;    // the exporter closed its export, or opened none
bool arena_freed;      // the arena was deleted
bool closed;           // the executor was closed, as its lifetime word reads
byte arenas = 1;       // the arenas made with the executor and not freed
bool executor_released; // the executor's pool and devices were released
bool stranger_done;    // the exporter's call on another arena returned
bool executor_freed;   // the executor's shell was deleted

/** Advances the generation for @p call, under the arena it holds. */
inline advance(t, call, before) {
    atomic {
        read_modify_write(t, generation, order_relaxed, before, before + 1);
        advances[call]++;
        tag[call] = before + 1
    }
}

/** Lets the arena go, as the call holding it. */
inline release_arena(t, call) {
    atomic {
        store(t, holder, order_release, 0);
        if
        :: passed[call] -> passed[call] = false; rewinding--
        :: else
        fi
    }
}

/** The count raised for an export. */
inline raise_exports(t, seen) { read_modify_write(t, exports, order_acq_rel, seen, seen + 1) }

/** The holder read after the count was raised, closing the count again on a held arena; @p opened
 *  says whether the export holds. */
inline read_holder(t, opened, seen) {
    fence_seq_cst(t);
    atomic {
        load(t, holder, order_acquire, seen);
        opened = (seen == 0);
        if
        :: opened -> exporting++; assert(rewinding == 0)
        :: else
        fi
    };
    if
    :: !opened -> read_modify_write(t, exports, order_release, seen, seen - 1)
    :: else
    fi
}

/** Closes an export that holds. */
inline export_close(t, seen) {
    atomic { exporting--; read_modify_write(t, exports, order_release, seen, seen - 1) }
}

/** Submits @p call: the arena's holder taken, the export count read, the executor's claim taken,
 *  and the call counted, or a refusal that let go of what it took. */
inline submit(t, call, outcome, seen, taken) {
    read_modify_write(t, holder, order_acq_rel, seen, 1);
    taken = (seen == 0);
    if
    :: !taken -> assert(advances[call] == 0); outcome = refused
    :: else ->
        if
        :: bump_site == at_take -> advance(t, call, seen)
        :: else
        fi;
        fence_seq_cst(t);
        atomic {
            load(t, exports, order_acquire, seen);
            if
            :: seen == 0 -> passed[call] = true; rewinding++
            :: else
            fi
        };
        if
        :: seen != 0 -> release_arena(t, call); assert(advances[call] == 0); outcome = refused
        :: else ->
            seen = 0;
            atomic {
                compare_exchange(t, holding, order_acquire, seen, 1, taken);
                assert(!executor_freed);
                if
                :: taken && closed -> store(t, holding, order_release, 0); wake(holding); taken = false
                :: else
                fi
            };
            if
            :: !taken -> release_arena(t, call); assert(advances[call] == 0); outcome = refused
            :: else ->
                if
                :: bump_site == after_claims -> advance(t, call, seen)
                :: else
                fi;
                read_modify_write(t, named_calls, order_relaxed, seen, seen + 1);
                outcome = admitted
            fi
        fi
    fi
}

/** Ends a submitted call: the arena let go and the executor's claim given back, then the call
 *  counted off once its outcome is published, touching no executor past the claim. */
inline end_call(t, call, seen) {
    release_arena(t, call);
    atomic { assert(!executor_freed); store(t, holding, order_release, 0); wake(holding) };
    atomic { read_modify_write(t, named_calls, order_release, seen, seen - 1); wake(named_calls) }
}

/** Takes the executor's claim once no call holds it, as @c take_idle_claim does. */
inline take_claim(t, seen, taken) {
    do
    :: seen = 0;
       compare_exchange(t, holding, order_acquire, seen, 1, taken);
       if
       :: taken -> break
       :: else -> wait_on(t, holding, 1, false)
       fi
    od
}

/** Releases the executor's pool and devices, as the one release its lifetime grants, under its
 *  claim so no call still drives them. */
inline release_executor(t, seen, taken) {
    if
    :: release_claim -> take_claim(t, seen, taken)
    :: else
    fi;
    atomic {
        assert(closed && (arenas == 0 || !arena_is_child) && !executor_released && !executor_freed);
        executor_released = true
    };
    if
    :: release_claim -> atomic { store(t, holding, order_release, 0); wake(holding) }
    :: else
    fi
}

/** A submitted call's body: its checks refuse the call, leaving the generation, or it rewinds the
 *  arena the router holds, advancing it, and writes its outputs. */
inline body(t, call, seen) {
    if
    :: end_call(t, call, seen); assert(advances[call] == 0)
    :: if
       :: bump_site == at_rewind -> advance(t, call, seen)
       :: else
       fi;
       atomic {
           store(t, outputs, order_relaxed, tag[call]);
           assert(exporting == 0 && !arena_freed && !executor_released)
       };
       end_call(t, call, seen);
       assert(advances[call] == 1)
    fi
}

/** The arena's free, which cannot fail: the calls naming it waited out, its memory given back
 *  through the executor, which it leaves, releasing it as the last arena of a closed one, and then
 *  the arena deleted, before the caller frees the executor. */
inline arena_free(t, seen, taken, releasing) {
    do
    :: load(t, named_calls, order_acquire, seen);
       if
       :: seen == 0 -> break
       :: else -> wait_on(t, named_calls, seen, false)
       fi
    od;
    atomic {
        assert(exporting == 0 && newest_value(exports) == 0);
        assert(!arena_is_child || (!executor_released && !executor_freed));
        arenas--;
        releasing = closed && arena_is_child
    };
    if
    :: releasing -> release_executor(t, seen, taken)
    :: else
    fi;
    arena_freed = true
}

/** Serves the owner's call once dispatched, holding the pool's view of the submission. */
proctype pool(byte t) {
    int seen;
    (dispatched != 0);
    if
    :: dispatched == 1 -> body(t, owner_call, seen)
    :: else
    fi
}

/** Reads the generation, submits its call and runs it, stamps its result, and copies it under an
 *  export while the generation reads the stamp; a call its body refused has no result to copy. */
proctype binding(byte t) {
    int seen, before, stamped, copied;
    bool taken, opened;
    byte outcome;
    load(t, generation, order_relaxed, before);
    submit(t, binding_call, outcome, seen, taken);
    if
    :: outcome == admitted ->
        body(t, binding_call, seen);
        stamped = before + 1;
        if
        :: advances[binding_call] == 0
        :: advances[binding_call] != 0 && copy_bracket ->
            raise_exports(t, seen);
            read_holder(t, opened, seen);
            if
            :: opened ->
                load(t, generation, order_relaxed, seen);
                if
                :: seen == stamped -> load(t, outputs, order_relaxed, copied); assert(copied == stamped)
                :: else
                fi;
                export_close(t, seen)
            :: else
            fi
        :: advances[binding_call] != 0 && !copy_bracket ->
            load(t, generation, order_relaxed, seen);
            if
            :: seen == stamped -> load(t, outputs, order_relaxed, copied); assert(copied == stamped)
            :: else
            fi
        fi
    :: else
    fi;
    binding_done = true
}

/** Opens one export, holds it, and closes it, before the owner frees the arena; then makes a call
 *  on another arena of the executor, which takes the claim if free and, reading the executor open,
 *  drives its pool and devices before giving the claim back. */
proctype exporter(byte t) {
    int seen;
    bool opened, taken, drives;
    raise_exports(t, seen);
    read_holder(t, opened, seen);
    if
    :: opened -> export_close(t, seen)
    :: else
    fi;
    exporter_done = true;
    seen = 0;
    compare_exchange(t, holding, order_acquire, seen, 1, taken);
    if
    :: taken ->
        atomic { assert(!executor_freed); drives = !closed };
        if
        :: drives -> assert(!executor_released)
        :: else
        fi;
        atomic { store(t, holding, order_release, 0); wake(holding) }
    :: else
    fi;
    stranger_done = true
}

/** Submits its deferred call, refused by the pool or dispatched to it, then frees the arena once
 *  the binding dropped its result and the exporter closed its export, as the documented order asks;
 *  the free waits out a deferred call itself. */
proctype owner(byte t) {
    int seen;
    bool taken, releasing;
    byte outcome;
    submit(t, owner_call, outcome, seen, taken);
    if
    :: outcome == admitted ->
        if
        :: atomic { merge_view(t, pool_thread); dispatched = 1 }
        :: end_call(t, owner_call, seen); assert(advances[owner_call] == 0); dispatched = 2
        fi
    :: else -> dispatched = 2
    fi;
    binding_done && exporter_done;
    arena_free(t, seen, taken, releasing)
}

/** Closes the executor once the binding and the export are done, racing the arena's free and the
 *  call on another arena, releasing it under the claim when no arena is left, then deletes the
 *  shell once the arena was freed and every other call returned, as the documented order asks. */
proctype executor(byte t) {
    int seen;
    bool taken, releasing;
    binding_done && exporter_done;
    atomic { closed = true; releasing = (arenas == 0 || !arena_is_child) };
    take_claim(t, seen, taken);
    if
    :: releasing -> atomic { assert(!executor_released); executor_released = true }
    :: else
    fi;
    atomic { store(t, holding, order_release, 0); wake(holding) };
    arena_freed && stranger_done;
    take_claim(t, seen, taken);
    executor_freed = true
}

/** The owner's @c arena_init made the arena, and every role starts seeing it. */
init {
    atomic {
        merge_view(owner_thread, pool_thread);
        merge_view(owner_thread, binding_thread);
        merge_view(owner_thread, exporter_thread);
        merge_view(owner_thread, executor_thread);
        run pool(pool_thread);
        run binding(binding_thread);
        run exporter(exporter_thread);
        run owner(owner_thread);
        run executor(executor_thread)
    }
}

#else

/** The roles' threads: the call, the two closes of its arena, the exporter and the owner. */
#define call_thread 0
#define first_closer 1
#define second_closer 2
#define export_thread 3
#define owner_of_all 4

/** The closed bit above the calls inside, and the holder's value a close seals the claim with. */
#define closed_bit 8
#define calls_of(w) ((w) & 7)
#define sealed 2

/** The values of @c status : the call submitted, or final. */
#define deferred 0
#define final 1

bool admitted_call;   // the call was let in, so a close waits for it
bool arrays_freed;    // the owner freed the arrays those lists are
bool memory_released; // the arena's memory was released
bool arena_deleted;   // the arena's shell was deleted
bool export_open;     // an export holds
bool export_done;     // the exporter returned
byte closers_done;    // closes that returned for good

/** Takes the holder for thread @p t if it is free; @p seen says what it held. An exchange writes
 *  held over held where a compare-exchange writes nothing, which no reader can tell apart. */
inline take_holder(t, seen) {
    atomic {
        assert(!arena_deleted);
        read_modify_write_if(t, holder, order_acq_rel, seen == 0, seen, 1)
    }
}

/** Stores @p value to the holder the calling thread took, and wakes whoever waits for it. */
inline drop_holder(t, value) {
    atomic { assert(!arena_deleted); store(t, holder, order_release, value); wake(holder) }
}

/** Takes the holder once nothing holds it, or finds it sealed. */
inline take_when_free(t, seen) {
    do
    :: take_holder(t, seen);
       if
       :: seen != 1 -> break
       :: else -> wait_on(t, holder, 1, false)
       fi
    od
}

/** The export count, read after the holder was taken. */
inline read_exports(t, seen) { fence_seq_cst(t); load(t, exports, order_acquire, seen) }

/** Leaves the arena's lifetime, reading the caller's array first where a list names the handle. */
inline leave_arena(t, seen) {
    atomic {
        assert(!arena_deleted && !(names_lists && arrays_freed));
        read_modify_write(t, named_calls, order_release, seen, seen - 1);
        wake(named_calls)
    }
}

/** Enters the arena's lifetime, undone at once where it is closed; a sealed claim's count admits
 *  every call, which then finds the claim sealed. */
inline enter_arena(t, seen, counted) {
    atomic { assert(!arena_deleted); read_modify_write(t, named_calls, order_relaxed, seen, seen + 1) };
    if
    :: seen >= closed_bit -> leave_arena(t, seen)
    :: else -> counted = true; admitted_call = admitted_call || !sealed_claim
    fi
}

/** Waits until no call is inside the arena. */
inline wait_calls_out(t, seen) {
    do
    :: load(t, named_calls, order_acquire, seen);
       if
       :: calls_of(seen) == 0 -> break
       :: else -> wait_on(t, named_calls, seen, false)
       fi
    od
}

/** Releases the arena's memory, which nothing reads or writes any more. */
inline release_memory() {
    atomic { assert(!memory_released && !export_open && !arena_deleted); memory_released = true }
}

/** Publishes the final status, waking whoever waits on the outcome. */
inline publish(t) { atomic { store(t, status, order_release, final); wake(status) } }

/** Closes the arena's lifetime and releases its memory if no close did, as an engine with a closed
 *  bit spells it; a repeated close of the lifetime returns at once. */
inline close_lifetime(t, seen) {
    read_modify_write(t, named_calls, order_relaxed, seen, seen | closed_bit);
    if
    :: seen >= closed_bit
    :: else ->
        wait_calls_out(t, seen);
        if
        :: !hold_to_the_end -> drop_holder(t, 0)
        :: else
        fi;
        release_memory();
        seen = 0
    fi
}

/** One call: it holds the arena and enters its lifetime, in either order, as a call with or without
 *  an executor does, writes its outputs if neither refused, then lets the arena go, publishes and
 *  leaves; a call naming lists leaves first. */
proctype caller(byte t) {
    int seen;
    bool holds, counted;
    if
    :: enters_first || sealed_claim -> enter_arena(t, seen, counted)
    :: else
    fi;
    if
    :: seen >= closed_bit
    :: else ->
        seen = 0;
        take_holder(t, seen);
        holds = (seen == 0);
        if
        :: holds ->
            read_exports(t, seen);
            if
            :: seen == 0 && !counted -> enter_arena(t, seen, counted); seen = (counted -> 0 : 1)
            :: else
            fi;
            if
            :: seen == 0 -> atomic { admitted_call = true; assert(!memory_released && !export_open) }
            :: else
            fi;
            drop_holder(t, 0)
        :: else
        fi
    fi;
    if
    :: counted && ((names_lists && !lists_left_last) || publish_last) -> leave_arena(t, seen); publish(t)
    :: counted && !((names_lists && !lists_left_last) || publish_last) -> publish(t); leave_arena(t, seen)
    :: else -> publish(t)
    fi
}

/** One close of the arena, and another once the export that refused it closed. */
proctype closer(byte t) {
    int seen;
    bool was_inside;
    do
    :: take_when_free(t, seen);
       if
       :: seen == sealed -> break
       :: else -> load(t, named_calls, order_relaxed, seen)
       fi;
       if
       :: seen >= closed_bit && closed_before_exports -> drop_holder(t, 0); break
       :: else
       fi;
       read_exports(t, seen);
       if
       :: seen != 0 ->
           assert(!memory_released);
           drop_holder(t, 0);
           atomic { export_done; merge_view(export_thread, t) }
       :: else ->
           if
           :: sealed_claim ->
               if
               :: !hold_to_the_end -> drop_holder(t, sealed)
               :: else
               fi;
               wait_calls_out(t, seen);
               release_memory();
               if
               :: hold_to_the_end -> drop_holder(t, sealed)
               :: else
               fi
           :: else ->
               close_lifetime(t, seen);
               if
               :: hold_to_the_end || seen >= closed_bit -> drop_holder(t, 0)
               :: else
               fi
           fi;
           break
       fi
    od;
    assert(memory_released);
    was_inside = admitted_call && !names_lists;
    load(t, status, order_relaxed, seen);
    assert(!was_inside || seen == final);
    closers_done++
}

/** Opens an export: raises the count, reads the holder, then whether the arena was closed, and
 *  reads its memory before closing the export. */
proctype export_reader(byte t) {
    int seen;
    bool found_closed;
    if
    :: !export_reads_hold_first && sealed_claim -> load(t, holder, order_acquire, seen); found_closed = (seen == sealed)
    :: else
    fi;
    if
    :: found_closed
    :: else ->
        read_modify_write(t, exports, order_acq_rel, seen, seen + 1);
        if
        :: !export_reads_hold_first && !sealed_claim ->
            load(t, named_calls, order_relaxed, seen);
            found_closed = (seen >= closed_bit)
        :: else
        fi;
        fence_seq_cst(t);
        load(t, holder, order_acquire, seen);
        found_closed = found_closed || seen == 1 || (export_reads_hold_first && seen == sealed);
        if
        :: export_reads_hold_first && !sealed_claim && !found_closed ->
            load(t, named_calls, order_relaxed, seen);
            found_closed = (seen >= closed_bit)
        :: else
        fi;
        if
        :: !found_closed ->
            atomic { export_open = true; assert(!memory_released) };
            export_open = false
        :: else
        fi;
        read_modify_write(t, exports, order_release, seen, seen - 1)
    fi;
    export_done = true
}

/** Waits for the final outcome, frees the arrays the call borrowed, and, once both closes and the
 *  export returned, or before any close where neither runs first, frees the arena. */
proctype arena_owner(byte t) {
    int seen;
    do
    :: load(t, status, order_acquire, seen);
       if
       :: seen == final -> break
       :: else -> wait_on(t, status, deferred, false)
       fi
    od;
    arrays_freed = true;
    atomic { closers_done == 2 && export_done; merge_view(first_closer, t); merge_view(second_closer, t); merge_view(export_thread, t) };
    if
    :: sealed_claim ->
        take_when_free(t, seen);
        wait_calls_out(t, seen);
        if
        :: !memory_released -> release_memory()
        :: else
        fi
    :: else -> close_lifetime(t, seen)
    fi;
    arena_deleted = true
}

/** Either both closes run, or none does and the free alone releases the arena. */
init {
    atomic {
        run caller(call_thread);
        run export_reader(export_thread);
        run arena_owner(owner_of_all);
        if
        :: run closer(first_closer); run closer(second_closer)
        :: closers_done = 2
        fi
    }
}

#endif
