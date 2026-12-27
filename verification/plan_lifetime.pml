/**
 *  @file verification/plan_lifetime.pml
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief Spin model of a refine or reshard plan's end: a deferred call opening or continuing the
 *      plan, finishes that close its round and never free it, the free that always does, and the
 *      close of its index.
 *
 *  The owner submits a deferred call. One continuing a plan, a child of the index, counts itself on
 *  both; one opening it counts on the index alone, fills the owner's slot on the pool's thread, and
 *  the owner reads that slot once the call is final. An index closed before it counts the plan has
 *  that call free the engine's plan while still inside the index, and leave the slot empty. The
 *  owner then submits up to two finishes, and beside them a call on another executor, which that
 *  executor alone refuses, as a plan never changes its own. A finish finding the executor claimed
 *  is refused with nothing touched, and so is one finding the index closed. One that runs frees the
 *  engine's plan and leaves the index, so all that stays is a shell, which a second finish refuses
 *  as finished. The owner frees the plan at any point after, without waiting for a finish: the free
 *  waits out the calls counted on the plan by itself, and closes the round if no finish did.
 *  Another thread closes the index anywhere in between. The counts are those of ForkUnion's
 *  @c lifetime_t, scaled down: three bits of calls, one child.
 *
 *  - An opened plan is freed exactly once, by its free, and its round is closed exactly once.
 *  - The index is released exactly once, and only after the round was closed.
 *  - No call and no free touches a freed plan, a released index or a deleted shell, and each free
 *    sees every write the calls made before it.
 *
 *  @budget 2048
 *  @verify pass sc,rc11
 *  @verify fail sc finish_frees=true: a finish freeing its plan leaves the owner's free a deleted
 *      plan to free
 *  @verify fail sc finish_empties=false: a finish leaving the engine's plan named has the free
 *      close the round again
 *  @verify fail sc finish_counts=false: a finish that does not count itself on its plan has the
 *      free delete it underneath
 *  @verify fail sc free_waits=false: a free that waits for no call deletes the plan the deferred
 *      call is still running
 *  @verify fail sc free_closes=false: a free that leaves an unfinished round open keeps the index
 *      closed to insertions, and never releases a closed one
 *  @verify fail sc plan_is_child=false: an index that does not count its plan is released while the
 *      plan has yet to reopen it
 *  @verify fail sc waits_opening=false: an owner reading its slot before the opening call is final
 *      leaks the plan
 *  @verify fail sc close_keeps_shell=false: a close of the index that also deletes its shell leaves
 *      the round's end nothing to leave
 *  @verify fail sc opening_frees=false: an opening call that leaves the index before it frees the
 *      engine's plan reopens an index its close released
 *  @verify fail sc call_compares=false: a call on another executor that reads the engine's plan
 *      first runs one a finish closes underneath
 *  @verify fail rc11 leave_order=order_relaxed: a call leaving the plan without a release has the
 *      free read the engine's plan from before the finish freed it
 *  @verify fail rc11 final_order=order_relaxed: a status published without a release has the owner
 *      read its slot from before the call filled it
 */
#define thread_count 3
#define location_count 7
#define history_depth 11
#include <weak_memory.pml>
#include <monitor_wait.pml>

/** The words: the lifetimes of the plan and of the index, the executor's claim, the engine's plan,
 *  a field of the index the calls write, the owner's slot, and the deferred call's status. */
#define plan_word 0
#define index_word 1
#define claim 2
#define engine_plan 3
#define index_field 4
#define slot 5
#define call_status 6

/** A lifetime's fields, scaled down from bits 31, 30, 16 and 0. */
#define closed 32
#define released 16
#define child_unit 8
#define calls_mask 7
#define calls_of(w) ((w) & calls_mask)
#define has_child(w) (((w) & child_unit) != 0)
#define closed_of(w) (((w) & closed) != 0)
#define released_of(w) (((w) & released) != 0)

/** The threads: the pool's worker serving the deferred calls, the plan's owner, and the closer. */
#define pool_thread 0
#define owner_thread 1
#define closer_thread 2

/** The knobs: the library's choices, each overridden by a <tt>@verify</tt> line. */
#ifndef finish_frees
#define finish_frees false
#endif
#ifndef finish_empties
#define finish_empties true
#endif
#ifndef finish_counts
#define finish_counts true
#endif
#ifndef free_waits
#define free_waits true
#endif
#ifndef free_closes
#define free_closes true
#endif
#ifndef plan_is_child
#define plan_is_child true
#endif
#ifndef waits_opening
#define waits_opening true
#endif
#ifndef close_keeps_shell
#define close_keeps_shell true
#endif
#ifndef opening_frees
#define opening_frees true
#endif
#ifndef call_compares
#define call_compares true
#endif
#ifndef leave_order
#define leave_order order_release
#endif
#ifndef final_order
#define final_order order_release
#endif

byte finishes_handed;  // finishes the executor admitted
bool owner_done;       // the owner submits nothing more
bool call_dispatched;  // the deferred call naming the plan reached the pool
bool call_opens;       // that call opens the plan, rather than continuing it
bool plan_opened;      // the plan exists
bool index_written;    // the deferred call wrote the index's field
bool round_closed;     // the engine's plan was freed, which reopens the index
bool plan_freed;       // the plan was deleted
bool index_released;   // the index gave up what it holds
bool shell_deleted;    // nothing holds the index's shell any more
byte roles_finished;   // roles returned, so the last one checks that nothing leaked

/** Waits until at most @p allowed calls are inside the lifetime @p word_location. */
inline wait_for_calls(t, word_location, allowed, seen) {
    do
    :: load(t, word_location, order_acquire, seen);
       if
       :: calls_of(seen) <= (allowed) -> break
       :: else -> wait_on(t, word_location, seen, false)
       fi
    od
}

/** A call or a claimer goes out of the lifetime @p word_location. */
inline leave(t, word_location, seen) {
    atomic { read_modify_write(t, word_location, leave_order, seen, seen - 1); wake(word_location) }
}

/** Takes the release of a closed index no child holds, waits to be the only one inside, releases
 *  what the index holds and leaves; finding the release taken, waits for it to end. */
inline claim_release(t, seen, wrote) {
    read_modify_write_if(t, index_word, order_relaxed, !released_of(seen) && !has_child(seen), seen,
                         seen + released + 1);
    if
    :: released_of(seen) -> wait_for_calls(t, index_word, 0, seen)
    :: !released_of(seen) && has_child(seen) -> skip
    :: else ->
        wait_for_calls(t, index_word, 1, seen);
        load(t, index_field, order_relaxed, wrote);
        atomic { assert(!index_released && wrote == index_written); index_released = true };
        leave(t, index_word, seen)
    fi
}

/** Closes the round, as a finish that ran and a free finding it open both do: frees the engine's
 *  plan and leaves the index, releasing a closed one. */
inline close_round(t, seen, wrote) {
    atomic { assert(!plan_freed && !round_closed && !index_released); round_closed = true };
    if
    :: finish_empties -> store(t, engine_plan, order_relaxed, 0)
    :: else
    fi;
    if
    :: plan_is_child ->
        atomic {
            assert(!shell_deleted);
            read_modify_write(t, index_word, order_release, seen, seen - child_unit);
            wake(index_word)
        };
        if
        :: closed_of(seen) -> claim_release(t, seen, wrote)
        :: else
        fi
    :: else
    fi
}

/** Frees the plan, finished or not, once the calls counted on it ran out. */
inline free_plan(t, seen, wrote) {
    atomic { assert(!plan_freed); read_modify_write(t, plan_word, order_relaxed, seen, seen | closed) };
    if
    :: free_waits -> wait_for_calls(t, plan_word, 0, seen)
    :: else
    fi;
    load(t, engine_plan, order_relaxed, seen);
    if
    :: seen == 1 && free_closes -> close_round(t, seen, wrote)
    :: else
    fi;
    atomic { assert(!plan_freed); plan_freed = true }
}

/** Serves one admitted finish: refuses a finished plan and a closed index, or closes the round. */
inline serve_finish(t, seen, wrote) {
    atomic { assert(!plan_freed); load(t, engine_plan, order_relaxed, seen) };
    if
    :: seen == 0 -> assert(round_closed)
    :: else ->
        load(t, index_word, order_relaxed, seen);
        if
        :: closed_of(seen) -> skip
        :: else ->
            // The plan alone keeps the index's contents, as a finish does not count itself on it
            load(t, index_field, order_relaxed, wrote);
            atomic { assert(!index_released && wrote == index_written) };
            close_round(t, seen, wrote);
            if
            :: finish_frees -> plan_freed = true
            :: else
            fi
        fi
    fi;
    if
    :: finish_counts -> atomic { assert(!plan_freed || finish_frees); leave(t, plan_word, seen) }
    :: else
    fi;
    store(t, claim, order_release, 0)
}

/** Refuses a call on another executor, which takes no turns with the finishes: it compares that
 *  executor, or without @c call_compares reads the engine's plan and runs an open one. */
inline refuse_elsewhere(t, seen) {
    read_modify_write(t, plan_word, order_relaxed, seen, seen + 1);
    if
    :: call_compares
    :: else ->
        load(t, engine_plan, order_relaxed, seen);
        assert(seen == 0 || !round_closed)
    fi;
    leave(t, plan_word, seen)
}

/** The last role to return checks an opened plan was closed and freed, and the index released. */
inline return_role() {
    atomic {
        roles_finished++;
        if
        :: roles_finished == thread_count ->
            assert(plan_freed == plan_opened && round_closed == plan_opened && index_released)
        :: else
        fi
    }
}

/** Serves the deferred call, admitted on the index or refusing it as closed, then the finishes. */
proctype pool(byte t) {
    int seen, wrote;
    bool admitted, half_made;
    byte finishes_served;
    (call_dispatched);
    read_modify_write(t, index_word, order_relaxed, seen, seen + 1);
    admitted = !closed_of(seen);
    if
    :: admitted && call_opens ->
        read_modify_write_if(t, index_word, order_relaxed, !closed_of(seen), seen,
                             seen + (plan_is_child -> child_unit : 0));
        admitted = !closed_of(seen);
        half_made = !admitted;
        if
        :: admitted ->
            store(t, engine_plan, order_relaxed, 1);
            atomic { store(t, slot, order_relaxed, 1); plan_opened = true }
        :: half_made && opening_frees -> atomic { assert(!index_released); half_made = false }
        :: else
        fi
    :: else
    fi;
    if
    :: admitted -> atomic { assert(!index_released); store(t, index_field, order_relaxed, 1); index_written = true }
    :: else
    fi;
    leave(t, index_word, seen);
    if
    :: half_made -> assert(!index_released)
    :: else
    fi;
    if
    :: !call_opens -> atomic { assert(!plan_freed); leave(t, plan_word, seen) }
    :: else
    fi;
    store(t, claim, order_release, 0);
    atomic { store(t, call_status, final_order, 1); wake(call_status) };

    do
    :: finishes_served != finishes_handed -> serve_finish(t, seen, wrote); finishes_served++
    :: owner_done && finishes_served == finishes_handed -> break
    od;
    return_role()
}

/** Submits the deferred call, then up to two finishes and a call on another executor, and frees the
 *  plan. */
proctype owner(byte t) {
    int seen, wrote;
    bool holds_plan, called_elsewhere;
    byte finishes_submitted;
    read_modify_write(t, claim, order_acquire, seen, 1);
    assert(seen == 0);
    if
    :: !call_opens -> read_modify_write(t, plan_word, order_relaxed, seen, seen + 1); holds_plan = true
    :: else
    fi;
    atomic { merge_view(t, pool_thread); call_dispatched = true };
    if
    :: call_opens ->
        do
        :: !waits_opening -> break
        :: waits_opening ->
            load(t, call_status, order_acquire, seen);
            if
            :: seen == 1 -> break
            :: else -> wait_on(t, call_status, seen, false)
            fi
        od;
        load(t, slot, order_relaxed, seen);
        holds_plan = seen == 1
    :: else
    fi;
    do
    :: holds_plan && finishes_submitted < 2 ->
        finishes_submitted++;
        read_modify_write(t, claim, order_acquire, seen, 1);
        if
        :: seen == 0 ->
            if
            :: finish_counts -> read_modify_write(t, plan_word, order_relaxed, seen, seen + 1)
            :: else
            fi;
            atomic { merge_view(t, pool_thread); finishes_handed++ }
        :: else
        fi
    :: holds_plan && !called_elsewhere -> called_elsewhere = true; refuse_elsewhere(t, seen)
    :: true -> break
    od;
    if
    :: holds_plan -> free_plan(t, seen, wrote)
    :: else
    fi;
    atomic { shell_deleted = true; owner_done = true };
    return_role()
}

/** Closes the index: refuses later calls, waits for the ones inside, and releases it, or leaves the
 *  release to the end of the round. */
proctype closer(byte t) {
    int seen, wrote;
    read_modify_write(t, index_word, order_relaxed, seen, seen | closed);
    wait_for_calls(t, index_word, 0, seen);
    claim_release(t, seen, wrote);
    if
    :: !close_keeps_shell -> shell_deleted = true
    :: else
    fi;
    return_role()
}

/** The plan is open and counted by its index, or the call opens it. */
init {
    atomic {
        if
        :: true -> call_opens = true
        :: true ->
            plan_opened = true;
            seed(engine_plan, 1);
            if
            :: plan_is_child -> seed(index_word, child_unit)
            :: else
            fi
        fi;
        run pool(pool_thread);
        run owner(owner_thread);
        run closer(closer_thread)
    }
}
