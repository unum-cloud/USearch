/**
 *  @file verification/arena_lifetime.pml
 *  @author Ash Vardanian
 *  @date November 26, 2026
 *  @brief Spin model of an arena's lifetime, one file in every engine: calls taking it, readers of
 *      its outputs, its closes and free, and the close and free of its executor.
 *
 *  A call takes the arena's holder, re-reads the reader count, takes the executor's claim, and its
 *  body, unless its checks refuse, rewinds the arena, which advances the generation once, and
 *  writes outputs tagged with that generation. A reader raises the count, then reads the holder.
 *  A call's end lets the arena and the claim go, publishes the outcome, then leaves the handles.
 *
 *  The @c calls scenario races two calls, a binding's stamped copy, a reader, and the frees in
 *  the order the caller keeps: the arena once every reader let go, then its executor, which may
 *  close before the arena's free, releasing its pool and devices whatever arenas are open.
 *
 *  The @c closing scenario races one call, two closes of its arena, a reader, and an owner that
 *  frees what the call borrowed once its outcome is final, then the arena. A close holds the arena
 *  until its memory is gone and refuses while outputs are held; the closer then retries. A call
 *  naming a reshard's lists reads the caller's arrays to leave the handles in them, so it leaves
 *  every handle before it publishes, and only that call may still read deferred after a close.
 *  Under @c sealed_claim the holder has a third value a close seals it with, and the calls inside
 *  are counted apart, as a database engine does.
 *
 *  The @c releasing scenario frees arenas two streams wrote, each finishing or failing for good,
 *  beside two closes of their executor. A close drains both streams, records whether they finished
 *  and destroys them, and the first closer then destroys the stream it had lent. One arena is
 *  freed by a thread of its own and one by a handler of a running call, while a drain or a new
 *  arena enters the executor. The arena's claim and readers stand aside here.
 *
 *  - No call writes while a reader holds, and no reader holds while a call may write.
 *  - A copy whose check passed reads outputs of its stamp: never falsely current.
 *  - A call refused at its take, at its claims, by the pool or by its body's own checks, all before
 *    the rewind, never advances; one that lands outputs advances once, as would one failing later.
 *  - Freed in that order, the arena frees nothing a call writes, and nothing touches the executor
 *    after its free.
 *  - No call drives the executor's pool and devices after their release.
 *  - No memory a stream may still write is freed, whichever thread drained it, and a close that
 *    returned leaves nobody waiting on a lent stream.
 *  - A close that succeeds returns once the memory is gone, whichever close released it, and once
 *    the outcome of every call that was inside is final.
 *  - The memory is released once, under no reader, and a refused close leaves it as it was.
 *  - Nothing reads a caller's array after the outcome is final, or the arena after its free.
 *
 *  @budget 6144
 *  @verify pass sc,rc11
 *  @verify fail rc11 handshake_fence=false: the take and the reader count reorder past the reads
 *      after them, so a call rewinds outputs a reader holds
 *  @verify fail sc copy_bracket=false: a copy checks the generation, then a call takes the arena
 *      and rewinds it before the copy, which reads the next call's outputs as current
 *  @verify fail sc bump_site=at_take: advanced at the take, a call the reader count refuses has
 *      advanced the generation anyway
 *  @verify fail sc bump_site=after_claims: advanced before the body ran, a call its body refuses
 *      has made the previous outputs read as stale
 *  @verify fail sc release_claim=false: a close releases its executor while a call on another arena
 *      still holds its claim and drives its pool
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
 *  @verify fail sc scenario=closing closed_before_readers=false: a second close reads the count a
 *      reader raised only to back out, and refuses an arena whose memory is already gone
 *  @verify fail sc scenario=closing reader_checks_holder_first=false: a reader that reads the arena
 *      open, then the holder a finished close let go, reads released memory
 *  @verify fail sc scenario=closing sealed_claim=true reader_checks_holder_first=false: a reader
 *      that looks for a close before it counts, then only for a held claim, reads on a sealed one
 *  @verify fail rc11 scenario=closing handshake_fence=false: the close's take and the reader's
 *      count reorder past the reads after them, so the close releases memory in use
 *  @verify pass sc,rc11 scenario=releasing
 *  @verify pass sc scenario=releasing guests=2
 *  @verify fail sc scenario=releasing repeat_waits=false: a second close returns between the closed
 *      bit and the release, and its caller destroys the stream the first one then drains
 *  @verify stuck sc scenario=releasing claims_first=true: a close holds the claim an entered drain
 *      waits for, and waits for that drain
 *  @verify fail sc scenario=releasing keeps_drain=false: an arena freed after a close forgets that
 *      the drain failed, and frees memory a stream still writes
 *  @verify fail sc scenario=releasing drains_every_stream=false: an arena is freed under the writes
 *      of the second stream
 *  @verify fail sc scenario=releasing free_enters=false: an arena's free, staying outside, waits on
 *      a stream the close destroyed
 *  @verify stuck sc scenario=releasing handler_waits=true: a handler freeing an arena waits for the
 *      close that waits for the handler's call
 *  @verify fail sc scenario=releasing init_enters=false: a new arena, checked open but not inside,
 *      reads a stream the close destroyed
 *  @verify fail sc scenario=releasing arena_is_child=true: a close leaves the streams to the last
 *      arena's free, which waits on the lent one after its owner destroyed it
 */

/** The scenarios: calls beside the frees, closes beside one call, or closes beside the frees. */
#define calls 0
#define closing 1
#define releasing 2
#ifndef scenario
#define scenario calls
#endif
#if scenario != calls && scenario != closing && scenario != releasing
#error "scenario is calls, closing or releasing"
#endif

/** The knob: how many other roles race the two closes of the @c releasing scenario. */
#ifndef guests
#define guests 1
#endif
#if guests != 1 && guests != 2
#error "guests is 1 or 2"
#endif

#if scenario == releasing && guests == 1
#define thread_count 3
#elif scenario == releasing
#define thread_count 4
#else
#define thread_count 5
#endif
#if scenario == closing
#define location_count 5
#define history_depth 16
#elif scenario == releasing
#define location_count 4
#define history_depth 16
#else
#define location_count 7
#define history_depth 12
#endif
#include <weak_memory.pml>
#include <monitor_wait.pml>

/** The words of both scenarios: the arena's holder, zero when free and one when held, its reader
 *  count, the calls naming it, which carry its closed bit, and the word standing in for every
 *  sequentially consistent pair. */
#define holder 0
#define reader_count 1
#define named_calls 2
#define fences 3

/** The words of one scenario: the arena's generation and outputs and the executor's claim, or the
 *  call's outcome. */
#define generation 4
#define outputs 5
#define holding 6
#define status 4

/** The roles' threads: the pool thread serving the owner's deferred call, the binding, the
 *  reader, which then calls on another arena, the owner of the arena, and the thread closing
 *  and freeing the executor. */
#define pool_thread 0
#define binding_thread 1
#define stamped_reader_thread 2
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
#define arena_is_child false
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
#ifndef closed_before_readers
#define closed_before_readers true
#endif
#ifndef reader_checks_holder_first
#define reader_checks_holder_first true
#endif
#ifndef repeat_waits
#define repeat_waits true
#endif
#ifndef claims_first
#define claims_first false
#endif
#ifndef keeps_drain
#define keeps_drain true
#endif
#ifndef drains_every_stream
#define drains_every_stream true
#endif
#ifndef free_enters
#define free_enters true
#endif
#ifndef handler_waits
#define handler_waits false
#endif
#ifndef init_enters
#define init_enters true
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
bool passed[2];        // the call holds the arena and read no reader
byte rewinding;        // calls that passed and have not let the arena go
byte readers;        // readers that read the arena free and have not let go
byte dispatched;       // the owner's call: 0 until submitted, 1 dispatched, 2 not
bool binding_done;     // the binding dropped its result, as its reference to the arena
bool stamped_reader_done;    // the reader let go, or never held
bool arena_freed;      // the arena was deleted
bool closed;           // the executor was closed, as its lifetime word reads
bool executor_released; // the executor's pool and devices were released
bool stranger_done;    // the reader's call on another arena returned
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

/** The count raised for a reader. */
inline raise_readers(t, seen) { read_modify_write(t, reader_count, order_acq_rel, seen, seen + 1) }

/** The holder read after the count was raised, closing the count again on a held arena; @p opened
 *  says whether the reader holds. */
inline read_holder(t, opened, seen) {
    fence_seq_cst(t);
    atomic {
        load(t, holder, order_acquire, seen);
        opened = (seen == 0);
        if
        :: opened -> readers++; assert(rewinding == 0)
        :: else
        fi
    };
    if
    :: !opened -> read_modify_write(t, reader_count, order_release, seen, seen - 1)
    :: else
    fi
}

/** Lets go of outputs a reader holds. */
inline reader_release(t, seen) {
    atomic { readers--; read_modify_write(t, reader_count, order_release, seen, seen - 1) }
}

/** Submits @p call: the arena's holder taken, the reader count read, the executor's claim taken,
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
            load(t, reader_count, order_acquire, seen);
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
    atomic { assert(closed && !executor_released && !executor_freed); executor_released = true };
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
           assert(readers == 0 && !arena_freed && !executor_released)
       };
       end_call(t, call, seen);
       assert(advances[call] == 1)
    fi
}

/** The arena's free, which cannot fail: the calls naming it waited out, its memory given back, and
 *  then the arena deleted, before the caller frees the executor whose shell it asks. */
inline arena_free(t, seen) {
    do
    :: load(t, named_calls, order_acquire, seen);
       if
       :: seen == 0 -> break
       :: else -> wait_on(t, named_calls, seen, false)
       fi
    od;
    atomic { assert(readers == 0 && newest_value(reader_count) == 0 && !executor_freed); arena_freed = true }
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

/** Reads the generation, submits its call and runs it, stamps its result, and copies it as a
 *  reader while the generation reads the stamp; a call its body refused has no result to copy. */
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
            raise_readers(t, seen);
            read_holder(t, opened, seen);
            if
            :: opened ->
                load(t, generation, order_relaxed, seen);
                if
                :: seen == stamped -> load(t, outputs, order_relaxed, copied); assert(copied == stamped)
                :: else
                fi;
                reader_release(t, seen)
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

/** Holds the outputs once and lets go of them, before the owner frees the arena; then makes a call
 *  on another arena of the executor, which takes the claim if free and, reading the executor open,
 *  drives its pool and devices before giving the claim back. */
proctype stamped_reader(byte t) {
    int seen;
    bool opened, taken, drives;
    raise_readers(t, seen);
    read_holder(t, opened, seen);
    if
    :: opened -> reader_release(t, seen)
    :: else
    fi;
    stamped_reader_done = true;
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
 *  the binding dropped its result and the reader let go, as the documented order asks;
 *  the free waits out a deferred call itself. */
proctype owner(byte t) {
    int seen;
    bool taken;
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
    binding_done && stamped_reader_done;
    arena_free(t, seen)
}

/** Closes the executor once the binding and the reader are done, racing the arena's free and the
 *  call on another arena, releasing it under the claim, then deletes the shell once the arena was
 *  freed and every other call returned, as the documented order asks. */
proctype executor(byte t) {
    int seen;
    bool taken;
    binding_done && stamped_reader_done;
    closed = true;
    release_executor(t, seen, taken);
    arena_freed && stranger_done;
    take_claim(t, seen, taken);
    executor_freed = true
}

/** The owner's @c arena_init made the arena, and every role starts seeing it. */
init {
    atomic {
        merge_view(owner_thread, pool_thread);
        merge_view(owner_thread, binding_thread);
        merge_view(owner_thread, stamped_reader_thread);
        merge_view(owner_thread, executor_thread);
        run pool(pool_thread);
        run binding(binding_thread);
        run stamped_reader(stamped_reader_thread);
        run owner(owner_thread);
        run executor(executor_thread)
    }
}

#elif scenario == closing

/** The roles' threads: the call, the two closes of its arena, the reader and the owner. */
#define call_thread 0
#define first_closer 1
#define second_closer 2
#define reader_thread 3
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
bool reader_open;     // a reader holds
bool reader_done;     // the reader returned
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

/** The reader count, read after the holder was taken. */
inline read_readers(t, seen) { fence_seq_cst(t); load(t, reader_count, order_acquire, seen) }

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
    atomic { assert(!memory_released && !reader_open && !arena_deleted); memory_released = true }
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
            read_readers(t, seen);
            if
            :: seen == 0 && !counted -> enter_arena(t, seen, counted); seen = (counted -> 0 : 1)
            :: else
            fi;
            if
            :: seen == 0 -> atomic { admitted_call = true; assert(!memory_released && !reader_open) }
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

/** One close of the arena, and another once the reader that refused it let go. */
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
       :: seen >= closed_bit && closed_before_readers -> drop_holder(t, 0); break
       :: else
       fi;
       read_readers(t, seen);
       if
       :: seen != 0 ->
           assert(!memory_released);
           drop_holder(t, 0);
           atomic { reader_done; merge_view(reader_thread, t) }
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

/** Holds the outputs: raises the count, reads the holder, then whether the arena was closed, and
 *  reads its memory before letting go. */
proctype outputs_reader(byte t) {
    int seen;
    bool found_closed;
    if
    :: !reader_checks_holder_first && sealed_claim -> load(t, holder, order_acquire, seen); found_closed = (seen == sealed)
    :: else
    fi;
    if
    :: found_closed
    :: else ->
        read_modify_write(t, reader_count, order_acq_rel, seen, seen + 1);
        if
        :: !reader_checks_holder_first && !sealed_claim ->
            load(t, named_calls, order_relaxed, seen);
            found_closed = (seen >= closed_bit)
        :: else
        fi;
        fence_seq_cst(t);
        load(t, holder, order_acquire, seen);
        found_closed = found_closed || seen == 1 || (reader_checks_holder_first && seen == sealed);
        if
        :: reader_checks_holder_first && !sealed_claim && !found_closed ->
            load(t, named_calls, order_relaxed, seen);
            found_closed = (seen >= closed_bit)
        :: else
        fi;
        if
        :: !found_closed ->
            atomic { reader_open = true; assert(!memory_released) };
            reader_open = false
        :: else
        fi;
        read_modify_write(t, reader_count, order_release, seen, seen - 1)
    fi;
    reader_done = true
}

/** Waits for the final outcome, frees the arrays the call borrowed, and, once both closes and the
 *  reader returned, or before any close where neither runs first, frees the arena. */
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
    atomic { closers_done == 2 && reader_done; merge_view(first_closer, t); merge_view(second_closer, t); merge_view(reader_thread, t) };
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
        run outputs_reader(reader_thread);
        run arena_owner(owner_of_all);
        if
        :: run closer(first_closer); run closer(second_closer)
        :: closers_done = 2
        fi
    }
}

#else

/** The words: the executor's lifetime, its claim, whether a close took the streams, and what that
 *  close found when it drained them. */
#define lifetime 0
#define claim 1
#define emptied 2
#define drained 3

/** The lifetime's fields, scaled down: the closed and released bits above the calls inside. */
#define closed_bit 16
#define released_bit 8
#define calls_of(w) ((w) & 7)
#define closed_of(w) ((w) >= closed_bit)
#define released_of(w) (((w) & released_bit) != 0)

/** The roles' threads: the closer that lent a stream and another one, and two guests out of the
 *  thread freeing an arena, the call whose handler frees another, and the drain or new arena
 *  entering the executor. */
#define lending_closer 0
#define other_closer 1
#define first_guest 2
#define second_guest 3

bool fails[2];         // the stream's device never finishes what it was given
bool writing[2];       // the stream may still write the arenas
bool streams_gone;     // a close destroyed its record of the streams
bool lent_destroyed;   // the first closer destroyed the stream it had lent
byte releases;         // closes that released the executor
byte arenas = 2;       // the arenas not freed
byte returned;         // roles that returned

/** Reads the executor's record of its streams, which has to be there. */
inline read_streams() { assert(!streams_gone && !lent_destroyed) }

/** Waits for stream @p s, clearing @p finished where its device failed. */
inline synchronize(s, finished) {
    atomic {
        read_streams();
        if
        :: fails[s] -> finished = false
        :: else -> writing[s] = false
        fi
    }
}

/** Waits for every stream, keeping a failure of any. */
inline drain_streams(finished) {
    finished = true;
    synchronize(0, finished);
    if
    :: drains_every_stream -> synchronize(1, finished)
    :: else
    fi
}

/** Takes the executor's claim once nobody holds it, or gives it back. */
inline take_claim(t, seen, taken) {
    do
    :: seen = 0;
       compare_exchange(t, claim, order_acquire, seen, 1, taken);
       if
       :: taken -> break
       :: else -> wait_on(t, claim, 1, false)
       fi
    od
}
inline give_claim(t) { atomic { store(t, claim, order_release, 0); wake(claim) } }

/** Leaves the executor's lifetime, or enters it, undone at once where it is closed. */
inline leave(t, seen) {
    atomic { read_modify_write(t, lifetime, order_release, seen, seen - 1); wake(lifetime) }
}
inline enter(t, seen, entered) {
    read_modify_write(t, lifetime, order_relaxed, seen, seen + 1);
    if
    :: closed_of(seen) -> leave(t, seen); entered = false
    :: else -> entered = true
    fi
}

/** Waits until at most @p allowed calls are inside the executor. */
inline wait_calls(t, allowed, seen) {
    do
    :: load(t, lifetime, order_acquire, seen);
       if
       :: calls_of(seen) <= (allowed) -> break
       :: else -> wait_on(t, lifetime, seen, false)
       fi
    od
}

/** Closes the executor: refuses later entries, waits out those inside, and releases once, under the
 *  claim, recording what the drain found; a close that lost the release waits until it is done. */
inline close_executor(t, seen, taken, finished) {
    if
    :: claims_first -> take_claim(t, seen, taken)
    :: else
    fi;
    read_modify_write(t, lifetime, order_relaxed, seen, seen | closed_bit);
    if
    :: closed_of(seen) && !repeat_waits
    :: else ->
        wait_calls(t, 0, seen);
        if
        :: arena_is_child && arenas != 0
        :: else ->
            read_modify_write_if(t, lifetime, order_relaxed, !released_of(seen), seen, seen + released_bit + 1);
            if
            :: released_of(seen) -> wait_calls(t, 0, seen)
            :: else ->
                wait_calls(t, 1, seen);
                if
                :: claims_first
                :: else -> take_claim(t, seen, taken)
                fi;
                drain_streams(finished);
                store(t, drained, order_relaxed, finished);
                atomic { streams_gone = true; releases++; store(t, emptied, order_relaxed, 1) };
                if
                :: claims_first
                :: else -> give_claim(t)
                fi;
                leave(t, seen)
            fi
        fi
    fi;
    if
    :: claims_first -> give_claim(t)
    :: else
    fi
}

/** Frees an arena both streams wrote: asks the streams while they exist, kept there by entering or,
 *  for a handler @p inside a call, by that call's claim, else what the close found once it is done;
 *  memory whose writers did not finish is given up instead. */
inline free_arena(t, inside, seen, entered, taken, finished) {
    entered = false;
    if
    :: free_enters -> enter(t, seen, entered)
    :: else
    fi;
    if
    :: free_enters && !entered && !arena_is_child && (!(inside) || handler_waits) ->
        close_executor(t, seen, taken, finished)
    :: else
    fi;
    load(t, emptied, order_relaxed, seen);
    if
    :: seen != 0 -> load(t, drained, order_relaxed, seen); finished = (seen != 0 || !keeps_drain)
    :: else -> drain_streams(finished)
    fi;
    if
    :: entered -> leave(t, seen)
    :: else
    fi;
    atomic { assert(!finished || (!writing[0] && !writing[1])); arenas-- }
}

/** The last role to return checks that the executor was released exactly once. */
inline finish() {
    atomic {
        returned++;
        if
        :: returned == thread_count -> assert(arena_is_child || releases == 1)
        :: else
        fi
    }
}

/** One close of the executor, after which the first closer destroys the stream it had lent. */
proctype closer(byte t) {
    int seen;
    bool taken, finished;
    close_executor(t, seen, taken, finished);
    if
    :: t == lending_closer -> lent_destroyed = true
    :: else
    fi;
    finish()
}

/** Frees one arena outside any call. */
proctype freeing(byte t) {
    int seen;
    bool entered, taken, finished;
    free_arena(t, false, seen, entered, taken, finished);
    finish()
}

/** One call, refused where the executor is claimed or closed, whose handler frees an arena its call
 *  does not name; a refused call's arena is freed after it returned. */
proctype caller(byte t) {
    int seen;
    bool entered, taken, finished, runs;
    compare_exchange(t, claim, order_acquire, seen, 1, taken);
    if
    :: taken ->
        load(t, lifetime, order_relaxed, seen);
        runs = !closed_of(seen);
        if
        :: runs -> free_arena(t, true, seen, entered, taken, finished)
        :: else
        fi;
        give_claim(t)
    :: else
    fi;
    if
    :: !runs -> free_arena(t, false, seen, entered, taken, finished)
    :: else
    fi;
    finish()
}

/** Enters the executor for a drain, which takes its claim, or for a new arena, which only reads the
 *  streams it will allocate beside. */
proctype entering(byte t) {
    int seen;
    bool entered, taken, finished;
    if
    :: enter(t, seen, entered);
       if
       :: entered -> take_claim(t, seen, taken); drain_streams(finished); give_claim(t); leave(t, seen)
       :: else
       fi
    :: init_enters ->
       enter(t, seen, entered);
       if
       :: entered -> read_streams(); leave(t, seen)
       :: else
       fi
    :: !init_enters ->
       load(t, lifetime, order_relaxed, seen);
       if
       :: !closed_of(seen) -> read_streams()
       :: else
       fi
    fi;
    finish()
}

/** An earlier call wrote both arenas from both streams, either of which may fail for good; the two
 *  closes race any one or two of the other roles, as all three together outgrow the search. */
init {
    atomic {
        writing[0] = true;
        writing[1] = true;
        if
        :: fails[0] = true
        :: skip
        fi;
        if
        :: fails[1] = true
        :: skip
        fi;
        run closer(lending_closer);
        run closer(other_closer);
        if
        :: guests == 1 -> run freeing(first_guest)
        :: guests == 1 -> run caller(first_guest)
        :: guests == 1 -> run entering(first_guest)
        :: guests == 2 -> run freeing(first_guest); run caller(second_guest)
        :: guests == 2 -> run freeing(first_guest); run entering(second_guest)
        :: guests == 2 -> run caller(first_guest); run entering(second_guest)
        fi
    }
}

#endif
