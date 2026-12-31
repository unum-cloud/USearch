/**
 *  @file python/lib.h
 *  @author Ash Vardanian
 *  @date August 16, 2026
 *  @brief Declarations shared by every USearch CPython translation unit.
 *
 *  One extension, one file per modality: @c types.c owns the vocabulary every modality
 *  shares, each @c <modality>_index.c owns its verbs, and @c lib.c owns the module glue
 *  alone. Types are defined once here and readied once in @c lib.c, so a @c Key crosses
 *  modality boundaries without a check ever failing.
 *
 *  @section python_calling_convention Latency, Quality, and Arguments Parsing
 *
 *  No PyBind11, NanoBind, or SWIG - only the CPython API, and never
 *  @c PyArg_ParseTupleAndKeywords, whose format specifiers are parsed at runtime and which
 *  cannot use the fast calling convention. Every verb is @c METH_FASTCALL | @c METH_KEYWORDS and
 *  binds its arguments through one table of names, @c usearch_py_arguments_parse.
 *
 *  @section python_receivers Receivers and Deferred Calls
 *
 *  The type of the object a verb is called on chooses where its call runs and how it completes: an
 *  index runs it on the calling thread, an @c On blocks on its executor, and a @c DeferredOn
 *  submits it there and answers a @c Deferred. A verb fills one call record, kept on the stack
 *  while it blocks and inside its @c Deferred once submitted, so one body serves every receiver and
 *  nothing the library views ever moves. Its result object is the output slot the library writes
 *  into, so a deferred call answers it as a blocking one does. The binding starts no threads, takes
 *  no locks and re-checks nothing the library refuses; it counts only the GPU arenas an executor
 *  made, since each frees on the executor's stream, so a close leaves its handle to the last of
 *  them. Callbacks never raise into the library: an exception escaping one goes to
 *  @c sys.unraisablehook and the callback answers cancel or reject. Dropping a @c Deferred waits on
 *  its outcome, and every other wait belongs to the C library.
 *
 *  @section python_buffers Buffer Protocol and NumPy Compatibility
 *
 *  Batch inputs arrive through PEP 3118 first and @c __array_interface__ second, so a PyTorch or
 *  TensorFlow tensor reaches the index without a NumPy round-trip and NumPy itself is never a
 *  build-time dependency. Every output whose length scales with the call lands in the @c Arena the
 *  caller passes and leaves as zero-copy results over it. A result uses its arena until the next
 *  call on that arena rewinds it, as a C view does.
 *
 *  @section python_arrow Arrow PyCapsule Interface
 *
 *  Anything else exporting @c __arrow_c_array__ or @c __arrow_c_stream__ reads as a third source,
 *  so a PyArrow or Polars column reaches the index with neither library imported: one chunk stays
 *  in place, and several gather once, since one call is one batch. Results export the same
 *  protocol over their arena, an exported array holding the arena until its release.
 *
 *  @section python_naming Naming
 *
 *  A Python object's structure takes its class name, @c Matches for @c usearch.Matches, and its type
 *  object @c MatchesType. A C helper shared through this header takes the @c usearch_py_ prefix and
 *  the @c _t suffix, since C has no namespaces. A helper one file keeps to itself takes only @c _t.
 */
#ifndef UNUM_USEARCH_PYTHON_LIB_H
#define UNUM_USEARCH_PYTHON_LIB_H

/*  CPython defines preprocessor macros that reach into the standard headers, so it leads rather
 *  than joining the third-party group; every unit here includes this file before anything else. */
#define PY_SSIZE_T_CLEAN
#include <Python.h> // `PyObject` - Python's C interface

#include <string.h> // `memcpy`, `memset` - copied & cleared records, for every unit

#include <stdarg.h>    // `va_list` - the cause-preserving raise
#include <stdatomic.h> // `atomic_load`, `atomic_exchange` - words threads share, for every unit
#include <stddef.h>    // `size_t` - counts & byte offsets
#include <stdint.h>    // `uint64_t` - fixed-width values

#include "usearch/arrow.h"            // `usearch_rows_view_from_arrow` - Arrow's arrays, for every unit
#include "usearch/dense_index.h"      // `usearch_dense_search` - the dense verbs, for every unit
#include "usearch/geospatial_index.h" // `usearch_geospatial_search` - the geospatial verbs, for every unit
#include "usearch/sequence_index.h"   // `usearch_sequence_search` - the sequence verbs, for every unit
#include "usearch/shapes_index.h"     // `usearch_shapes_search` - the shapes verbs, for every unit
#include "usearch/types.h"            // `usearch_outcome_t`, `usearch_executor_t` - what every modality shares

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Calling Convention

/** Compile-time constants of the binding layer. */
enum {

    /** Fast-call plus keywords, the calling convention every batch verb uses. */
    usearch_py_method_flags_k = METH_FASTCALL | METH_KEYWORDS,

    /** The rank ceiling every batch verb accepts: a matrix, or a vector read as one row. */
    usearch_py_max_rank_k = 2,

    /** Buffers one call views until it is final. */
    usearch_py_buffers_k = 3,

    /** Runs of keys one call views until it is final. */
    usearch_py_keys_k = 2,

    /** Heap blocks one call passes until it is final: ordinals and arrays of handles. */
    usearch_py_blocks_k = 4,

    /** Words of the C arguments one call holds, room for the widest verb and its own outputs. */
    usearch_py_arguments_words_k = 48,
};

/** Element count of a statically-sized table, which every naming table asks for. */
#define usearch_py_table_size_(table) (sizeof(table) / sizeof((table)[0]))

/** @p value divided by @p divisor, rounded up - the packing arithmetic sub-byte kinds need. */
static inline size_t usearch_py_divide_round_up_(size_t value, size_t divisor) {
    return value / divisor + (value % divisor != 0);
}

/** The address @p bytes past @p address, which every file here steps through by bytes. */
static inline void* usearch_py_advance_bytes_(void* address, size_t bytes) { return (usearch_byte_t*)address + bytes; }

/** The same as @c usearch_py_advance_bytes_ over memory the caller only reads. */
static inline void const* usearch_py_advance_bytes_const_(void const* address, size_t bytes) {
    return (usearch_byte_t const*)address + bytes;
}

/** One argument a verb takes and the slot its value lands in; a slot the caller skipped stays NULL. */
typedef struct usearch_py_argument_t {

    /** The keyword spelling, which also names the argument in every refusal. */
    char const* name;

    /** Where the viewed value lands. */
    PyObject** value;
} usearch_py_argument_t;

/**
 *  @brief Binds a fast-call's arguments to @p arguments, refusing unknown names, duplicates and missing ones.
 *
 *  The first @p positional_only arguments bind by position alone and must be given; the ones after
 *  them up to @p positional_max bind by position or by name; the rest bind by name alone.
 *
 *  @return 0 on success, -1 with a @c TypeError set otherwise.
 */
int usearch_py_arguments_parse(char const* verb, PyObject* const* args, Py_ssize_t positional_args_count,
                               PyObject* args_names_tuple, Py_ssize_t positional_only, Py_ssize_t positional_max,
                               usearch_py_argument_t const* arguments, size_t count);

#pragma endregion Calling Convention

#pragma region Buffer Views

/** Backing storage for a synthesized @c Py_buffer, so the @c __array_interface__
 *  fallback never allocates. Pair one with every @c usearch_py_matrix_from_object call and
 *  release it with @c usearch_py_buffer_release once the call is final. */
typedef struct usearch_py_buffer_backing_t {

    /** The buffer, exported by PEP 3118 or synthesized from @c __array_interface__ . */
    Py_buffer buffer;

    /** Per-axis extents the synthesized buffer points at; unused on the PEP 3118 path. */
    Py_ssize_t shape[usearch_py_max_rank_k];

    /** Per-axis byte strides the synthesized buffer points at; likewise unused. */
    Py_ssize_t strides[usearch_py_max_rank_k];

    /** The exporter a synthesized buffer views from, or the Arrow column one was read from, kept
     *  alive; NULL otherwise. */
    PyObject* synthesized_owner;

    /** Set when the exporter places the buffer in device memory, which no host code reads. */
    int device_memory;
} usearch_py_buffer_backing_t;

/**
 *  @brief Identities gathered for one batch, and whatever storage that gathering needed.
 *
 *  A caller passing an @c (N,16) buffer of identities hands us the array outright and @c owned
 *  stays @c NULL; a caller passing integers, as a list or a vector gathered in C, gets one
 *  allocation, freed by @c usearch_py_keys_release.
 */
typedef struct usearch_py_keys_t {

    /** The identities, aliasing @c owned or the exported buffer. */
    usearch_key_t* keys;

    /** The allocation backing @c keys, or NULL when they live in the caller's buffer. */
    usearch_key_t* owned;

    /** The exported buffer backing @c keys, zeroed when they were gathered. */
    usearch_py_buffer_backing_t backing;
} usearch_py_keys_t;

/**
 *  @brief The paths a residency arm views for the length of one factory call.
 *
 *  A path arrives as text and the ABI reads bytes, so the encoded objects have to outlive the
 *  call. The ABI reads the views contiguously, so the objects cannot ride inside them and
 *  trail them in the same block instead - one allocation, released as one.
 */
typedef struct usearch_py_paths_t {

    /** The run the arm reads, or NULL when the caller named no paths. */
    usearch_bytes_view_t* views;

    /** Paths the run holds; zero when the caller named none. */
    size_t count;
} usearch_py_paths_t;

#pragma endregion Buffer Views

#pragma region Shared Types

extern PyTypeObject KeyType;
extern PyTypeObject MatchType;
extern PyTypeObject MatchesType;
extern PyTypeObject ExecutorType;
extern PyTypeObject ArenaType;
extern PyTypeObject GPUDeviceType;
extern PyTypeObject ArenaBufferType;
extern PyTypeObject DenseVectorsType;
extern PyTypeObject DenseProductsType;
extern PyTypeObject MonolithType;
extern PyTypeObject DeferredType;
extern PyTypeObject OnType;
extern PyTypeObject DeferredOnType;
extern PyTypeObject BatchType;

extern PyTypeObject DenseIndexType;
extern PyTypeObject DenseMetadataType;
extern PyTypeObject DenseIndexDescriptionType;
extern PyTypeObject DenseReachabilityType;
extern PyTypeObject RefineReportType;
extern PyTypeObject SampleType;
extern PyTypeObject DenseTraversalStatsType;
extern PyTypeObject DenseRefinePlanType;
extern PyTypeObject DenseReshardPlanType;
extern PyTypeObject DenseCursorType;
extern PyTypeObject DenseBatchType;
extern PyTypeObject DenseSearchStreamType;

extern PyTypeObject SequenceIndexType;
extern PyTypeObject SequenceMetadataType;
extern PyTypeObject SequenceIndexDescriptionType;
extern PyTypeObject SequenceRefinePlanType;
extern PyTypeObject SequenceReshardPlanType;
extern PyTypeObject SequenceCursorType;
extern PyTypeObject ShapesIndexType;
extern PyTypeObject ShapesMetadataType;
extern PyTypeObject ShapesIndexDescriptionType;
extern PyTypeObject ShapesRefinePlanType;
extern PyTypeObject ShapesReshardPlanType;
extern PyTypeObject ShapesCursorType;
extern PyTypeObject GeospatialIndexType;
extern PyTypeObject GeospatialMetadataType;
extern PyTypeObject GeospatialIndexDescriptionType;
extern PyTypeObject GeospatialRefinePlanType;
extern PyTypeObject GeospatialReshardPlanType;
extern PyTypeObject GeospatialCursorType;

/** The layouts of the struct sequences, which `lib.c` readies through their own initializer. */
extern PyStructSequence_Desc usearch_py_match_desc;
extern PyStructSequence_Desc usearch_py_gpu_device_desc;
extern PyStructSequence_Desc usearch_py_dense_metadata_desc;
extern PyStructSequence_Desc usearch_py_sequence_metadata_desc;
extern PyStructSequence_Desc usearch_py_shapes_metadata_desc;
extern PyStructSequence_Desc usearch_py_geospatial_metadata_desc;

/** The base of the one exception class per failing status, subclassing @c RuntimeError. */
extern PyObject* ErrorType;

/** The workers a fanned-out verb runs on, owned apart from any index so one pool serves many. */
typedef struct Executor {
    PyObject ob_base;

    /** The library's executor, which @c close marks closed and the dealloc frees. */
    usearch_executor_t handle;
} Executor;

struct arena_buffer_dlpack_t;

/** The memory every output whose length scales with a call lands in, rewound by the next call
 *  handed it. */
typedef struct Arena {
    PyObject ob_base;
    usearch_arena_t handle;

    /** The @c Executor that made it, held until the arena is freed; NULL for the calling thread's
     *  host pages. */
    Executor* executor;

    /** That @c Executor when it drives GPUs, whose calls alone it serves; NULL for others, and once
     *  closed, which the library then refuses first. */
    _Atomic(Executor*) vram_executor;

    /** Dropped DLPack exports still held, whose consumers' streams the arena's stream must follow
     *  before its next call rewinds the memory, each closed once followed. */
    _Atomic(struct arena_buffer_dlpack_t*) unfollowed;
} Arena;

/** A C enum mirrored as an `enum.IntEnum`, its members spelled by the C name table. */
typedef struct usearch_py_enum_t {

    /** The class name, as `usearch` exports it, such as "Status". */
    char const* name;

    /** The lowest and highest values C spells; a gap spelling "unknown" or "unrecognized" is no member. */
    int first, last;

    /** A one-line wrapper over `usearch_status_name` and its siblings. */
    char const* (*spell)(int);

    /** The class, built once at module init and never written again. */
    PyObject* type;
} usearch_py_enum_t;

extern usearch_py_enum_t usearch_py_status, usearch_py_mood, usearch_py_dense_metric, usearch_py_dtype,
    usearch_py_residency, usearch_py_traversal, usearch_py_cpu_class, usearch_py_gpu_class, usearch_py_nvme_class;
extern usearch_py_enum_t usearch_py_sequence_metric, usearch_py_shapes_metric, usearch_py_geospatial_relation,
    usearch_py_refine_verdict, usearch_py_phase, usearch_py_predicate_cost, usearch_py_gpu_vendor;

/**
 *  @brief Builds every mirrored enum's class from `enum.IntEnum` and adds it to @p module, one
 *      member per value C spells, `out-of-memory` becoming `OUT_OF_MEMORY`.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_register_enums(PyObject* module);

/**
 *  @brief Reads a value of @p mirrored from an @c int, refusing a @c bool, text and values past a C
 *      @c int, and leaving C to refuse one no member holds.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_enum_from_object(PyObject* object, char const* field, usearch_py_enum_t const* mirrored, int* value);

/** The member of @p mirrored valued @p value; returns a new reference, or @c NULL with an exception set. */
PyObject* usearch_py_enum_to_object(usearch_py_enum_t const* mirrored, int value);

#pragma endregion Shared Types

#pragma region Calls

/** What a verb's receiver names: the index, the executor the call runs on and how it completes. */
typedef struct usearch_py_receiver_t {

    /** The receiver object, which a deferred call holds so its index and executor outlive the call. */
    PyObject* origin;

    /** The index the verb addresses, viewed from @c origin. */
    PyObject* index;

    /** The workers the call runs on; NULL runs it on the calling thread. */
    usearch_executor_t executor;

    /** The @c Executor object behind @c executor, borrowed from @c origin; NULL with none. */
    Executor* executor_object;

    /** Blocking for an index or an @c On, deferred for a @c DeferredOn. */
    usearch_completion_t completion;
} usearch_py_receiver_t;

/** An index or cursor bound to the executor its verbs run on; its type picks how they complete. */
typedef struct On {
    PyObject ob_base;

    /** The index or cursor the verbs address, held. */
    PyObject* index;

    /** The @c Executor the calls run on, held. */
    Executor* executor;
} On;

/** What every refine and reshard plan starts with: where the last call naming it stopped, the
 *  executor it was opened with, held until the plan is freed, and the call opening it, if any. */
typedef struct usearch_py_plan_t {
    PyObject ob_base;
    usearch_phase_progress_t progress;
    Executor* executor;
    struct usearch_py_call_t* opener;
} usearch_py_plan_t;

/** The verbs the receivers over one index type offer, which @c On and @c DeferredOn look up by the
 *  type of the index they hold, so one receiver type serves every modality. */
typedef struct usearch_py_receiver_verbs_t {

    /** The index or cursor type the receivers address. */
    PyTypeObject* index;

    /** The verbs an @c On offers, each blocking on its executor. */
    PyMethodDef* on;

    /** The verbs a @c DeferredOn offers, each answering a @c Deferred; cursors and streams block on
     *  every pull, so they are absent. */
    PyMethodDef* deferred_on;
} usearch_py_receiver_verbs_t;

extern usearch_py_receiver_verbs_t const usearch_py_dense_receiver_verbs, usearch_py_dense_cursor_receiver_verbs,
    usearch_py_sequence_receiver_verbs, usearch_py_sequence_cursor_receiver_verbs, usearch_py_shapes_receiver_verbs,
    usearch_py_shapes_cursor_receiver_verbs, usearch_py_geospatial_receiver_verbs,
    usearch_py_geospatial_cursor_receiver_verbs;

/**
 *  @brief Reads what @p self names: an index runs on the calling thread, an @c On or a @c DeferredOn on its executor.
 *  @return 0 on success, -1 with an exception set when the receiver's executor was closed.
 */
int usearch_py_receiver_from_object(PyObject* self, usearch_py_receiver_t* receiver);

/** A new @c On or @c DeferredOn, as @p type names, holding @p index and the @c Executor @p executor;
 *  NULL on failure. */
PyObject* usearch_py_on_new(PyTypeObject* type, PyObject* index, PyObject* executor);

/** The objects one call holds until it is final, each named by what the library reads through it;
 *  NULL where the call names none. */
typedef struct usearch_py_holds_t {
    PyObject* progress;
    PyObject* stats;
    PyObject* plan;
    PyObject* predicate;
    PyObject* path;
    PyObject* sources;
    PyObject* targets;
} usearch_py_holds_t;

/**
 *  @brief Everything one call keeps until it is final: on the stack while it blocks, inside its
 *      @c Deferred once submitted.
 *
 *  A verb fills the slots it needs and leaves the rest zeroed, so letting go of a call is the same
 *  for every verb, and the C arguments ride at the end, where the library reads them.
 */
typedef struct usearch_py_call_t {

    /** The outcome the library finishes. */
    usearch_outcome_t outcome;

    /** Builds the answer from outputs a call keeps in its arguments; NULL answers @c result. */
    PyObject* (*answer)(struct usearch_py_call_t* call);

    /** The @c Arena the outputs land in, held; NULL for a verb with none. */
    PyObject* arena;

    /** The arena's generation this call makes once it takes the arena, which its answer must
     *  still find. */
    uint64_t generation;

    /** The object the library writes the outputs into and the call answers; NULL answers None. */
    PyObject* result;

    /** Objects the library reads until the call is final, each held. */
    usearch_py_holds_t holds;

    /** Buffers the library reads until the call is final. */
    usearch_py_buffer_backing_t buffers[usearch_py_buffers_k];

    /** Keys the library reads until the call is final. */
    usearch_py_keys_t keys[usearch_py_keys_k];

    /** Paths the library reads until the call is final. */
    usearch_py_paths_t paths;

    /** Blocks the library reads until the call is final, freed with @c PyMem_Free. */
    void* blocks[usearch_py_blocks_k];

    /** The verb's C arguments, followed by any outputs @c answer converts. */
    uint64_t arguments[usearch_py_arguments_words_k];
} usearch_py_call_t;

/** Holds @p plan in @p call once no call is opening it; 0, or -1 with an exception set until then,
 *  as the call opening a plan writes its handle until it is final. */
int usearch_py_plan_hold(usearch_py_call_t* call, usearch_py_plan_t* plan);

/** Lets @p call open the plan it holds on the executor of @p receiver. */
void usearch_py_plan_open(usearch_py_call_t* call, usearch_py_receiver_t const* receiver);

/** A call a @c DeferredOn submitted, the object its allocation, so nothing it passes ever moves. */
typedef struct Deferred {
    PyObject ob_base;

    /** The receiver the call was made through, held so its index and executor outlive the call. */
    PyObject* origin;

    /** Nonzero once a thread took the call to answer it, and let go of its inputs. */
    atomic_int answering;

    /** The answer, once the call finished without raising. */
    _Atomic(PyObject*) answer;

    /** The exception, once the call finished raising it. */
    _Atomic(PyObject*) raised;

    usearch_py_call_t call;
} Deferred;

/**
 *  @brief Opens a call: the zeroed @p stack for a blocking receiver, or the record of a new
 *      @c Deferred holding @p receiver for a deferred one.
 *  @return The call to fill, or NULL with an exception set.
 */
usearch_py_call_t* usearch_py_call_open(usearch_py_receiver_t const* receiver, usearch_py_call_t* stack);

/** Answers a submitted @p call: a blocking one's answer or exception, or its @c Deferred. */
PyObject* usearch_py_call_finish(usearch_py_receiver_t const* receiver, usearch_py_call_t* call);

/** Lets go of a call whose fill failed, keeping the exception set; always returns NULL. */
PyObject* usearch_py_call_discard(usearch_py_receiver_t const* receiver, usearch_py_call_t* call);

/**
 *  @brief Reads an optional callable, holding it in @p callable and leaving NULL or None alone.
 *  @return 0 on success, -1 with a @c TypeError set when @p object is neither callable nor None.
 */
int usearch_py_callable_from_object(PyObject* object, char const* field, PyObject** callable);

/** The progress to register for @p callable and @p steps, the callable its state; NULL for none. */
usearch_progress_t usearch_py_progress_registered(PyObject* callable, size_t steps);

/**
 *  @brief Reads the predicate option @p object, a callable asked per key, a @c Batch or None,
 *      holding it in @p predicate and leaving NULL or None alone.
 *  @return 0 on success, -1 with a @c TypeError set otherwise.
 */
int usearch_py_predicate_from_object(PyObject* object, PyObject** predicate);

/** The predicate to register for @p predicate, which is its state: cheap per key for a callable,
 *  the cost a @c Batch carries for one; no trampoline for NULL. */
usearch_predicate_t usearch_py_predicate_registered(PyObject* predicate);

#pragma endregion Calls

#pragma region Shared Helpers

/**
 *  @brief Raises the class @p outcome 's status maps to when it holds a failure.
 *  @return -1 with an exception set when @p outcome failed, 0 otherwise.
 */
int usearch_py_raise_on_outcome(usearch_outcome_t const* outcome);

/**
 *  @brief Stores @p value under @p key in @p dict and drops the caller's reference to it, whether or not the store
 *      succeeds - the step a hand-built result dict repeats per field, in place of a @c Py_BuildValue format.
 *  @return -1 with an exception set when @p value is null or the store failed, 0 otherwise.
 */
int usearch_py_dict_steal_item(PyObject* dict, char const* key, PyObject* value);

/** Raises the @c Error subclass @p status maps to, with a formatted message, its @c status a @c Status member;
 *  always returns -1. */
int usearch_py_raise(usearch_status_t status, char const* format, ...);

/**
 *  @brief Raises @p kind with a formatted message, keeping whatever is already raised as its
 *      cause - the exporter's own diagnosis is more precise than any guess we could make.
 *  @return -1 with an exception set, always.
 */
int usearch_py_raise_from_cause(PyObject* kind, char const* format, ...);

/**
 *  @brief Reads one identity from an @c int, @c str, @c bytes, @c uuid.UUID, or a @c Key.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_key_from_object(PyObject* object, usearch_key_t* key);

/** Wraps sixteen identity bytes into a new @c Key; returns a new reference, or @c NULL. */
PyObject* usearch_py_key_to_object(usearch_key_t key);

/** Builds a new @c Match; returns a new reference, or @c NULL. */
PyObject* usearch_py_match_to_object(usearch_key_t key, usearch_distance_t distance);

/** A new struct sequence of @p type taking every one of @p fields, or NULL dropping them all when any is NULL. */
PyObject* usearch_py_struct_sequence_steal(PyTypeObject* type, PyObject** fields, Py_ssize_t count);

/**
 *  @brief The dtype @p name spells, accepting the canonical names alongside NumPy
 *      typestrings, dtype names and PEP 3118 format characters.
 *  @return The kind, or @c usearch_dtype_unknown_k when unrecognized.
 */
usearch_dtype_t usearch_py_dtype_from_spelling(char const* name, Py_ssize_t length);

/** Bytes one row of @p columns scalars of @p kind occupies, sub-byte packing included. */
size_t usearch_py_dtype_row_bytes(usearch_dtype_t kind, size_t columns);

/**
 *  @brief The @c memoryview format character for @p kind, or NULL when packing forbids one.
 *
 *  Sub-byte kinds hold a format in the naming table but pack several dimensions per byte, so
 *  a view cast to it would report the wrong extent; those leave as raw bytes instead.
 */
char const* usearch_py_dtype_buffer_format(usearch_dtype_t kind);

/**
 *  @brief Reads a @c DType member, or NULL or @c None to mean "not stated".
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_dtype_from_object(PyObject* object, char const* field, usearch_dtype_t* kind);

/**
 *  @brief Views a contiguous-rowed matrix through DLPack, versioned then legacy, an Arrow column,
 *      device then host, the CUDA Array Interface, PEP 3118, then @c __array_interface__ .
 *
 *  A one-dimensional input is read as a single row, matching the C surface's rule that one
 *  vector is a one-row matrix. Only the row stride may vary; a strided column would force a
 *  gather the SIMD kernels have no form for. The view reads and never writes, so an exporter
 *  that forbids writing is accepted.
 *
 *  @param[in] object The tensor-like input.
 *  @param[in] executor The call's executor, which follows a producer still writing, or NULL.
 *  @param[in] dtype_hint Names the dtype; unknown infers it from the buffer, and a named one
 *      must be as wide as the buffer's own items.
 *  @param[out] view The viewed matrix, whose @c columns counts logical dimensions rather than
 *      the storage units a sub-byte kind packs them into.
 *  @param[out] backing Storage the view points into; release it with @c usearch_py_buffer_release.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_matrix_from_object(PyObject* object, usearch_executor_t executor, usearch_dtype_t dtype_hint,
                                  usearch_matrix_view_t* view, usearch_py_buffer_backing_t* backing);

/**
 *  @brief Refuses a viewed matrix the host is about to read but cannot, releasing @p backing.
 *  @return 0 when the host reads it, -1 with a @c DeviceError set otherwise.
 */
int usearch_py_refuse_device_memory(usearch_py_buffer_backing_t* backing);

/** Orders the calls of @p executor after a foreign producer, its @p event or its @p stream, then
 *  waits for it from the host, as the host may read what it writes; 0, or -1 raising. */
int usearch_py_executor_follow_and_drain(usearch_executor_t executor, void* event, void* stream);

/** Releases whatever @c usearch_py_matrix_from_object acquired; a zeroed backing is a no-op. */
void usearch_py_buffer_release(usearch_py_buffer_backing_t* backing);

/**
 *  @brief Gathers @p expected identities from a buffer of 16-byte rows, an Arrow column of 16-byte
 *      keys or integers, or a sequence of keys.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_keys_from_object(PyObject* object, size_t expected, usearch_py_keys_t* batch);

/** Releases whatever @c usearch_py_keys_from_object acquired; a zeroed batch is a no-op. */
void usearch_py_keys_release(usearch_py_keys_t* batch);

/**
 *  @brief Views a filesystem path from a @c str, @c bytes, or @c os.PathLike.
 *  @param[out] decoded A new reference the caller must release once @p path is spent.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_path_from_object(PyObject* object, usearch_bytes_view_t* path, PyObject** decoded);

/** Readies and registers @c ErrorType and one subclass per failing status on @p module; returns 0 or -1. */
int usearch_py_register_error_types(PyObject* module);

/**
 *  @brief Reads a sequence of integers, such as NUMA node IDs, into a caller-freed array.
 *
 *  Residency variants view their arrays only for the duration of the factory call, so the
 *  allocation lives no longer than the constructor that made it.
 *
 *  @param[out] ordinals Receives a @c PyMem_Free -able array; @c NULL when @p object is NULL or @c None.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_ordinals_from_object(PyObject* object, char const* field, int32_t** ordinals, size_t* count);

/** Reads as @ref usearch_py_ordinals_from_object does the GPUs of a @c devices option, each a
 *  position in @c gpu_devices , a name such as "cuda:0" or a listed device, as that position. */
int usearch_py_devices_from_object(PyObject* object, int32_t** positions, size_t* count);

/** Reads as @ref usearch_py_devices_from_object does the @c devices that @p verb requires, refusing
 *  a call which left them out. */
int usearch_py_required_devices_from_object(char const* verb, PyObject* object, int32_t** positions, size_t* count);

/**
 *  @brief Reads a sequence of filesystem or transport identifiers a residency arm views.
 *
 *  A path arrives as text and the ABI reads bytes, so the encoded objects have to outlive the
 *  call; they trail the views in the same block, since the ABI reads the views contiguously.
 *
 *  @param[out] paths The run to hand the arm; release it with @c usearch_py_paths_release.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_paths_from_object(PyObject* object, usearch_py_paths_t* paths);

/** Releases the encoded paths and the block they share. */
void usearch_py_paths_release(usearch_py_paths_t* paths);

/** Reads a non-negative count, leaving @p value alone when @p object is NULL; returns 0 or -1 with an exception set. */
int usearch_py_size_from_object(PyObject* object, char const* field, size_t* value);

/** Reads an optional seed, leaving @p seed alone when @p object is NULL; returns 0 or -1 with an
 *  exception set. */
int usearch_py_seed_from_object(PyObject* object, uint64_t* seed);

/** Reads the class a placement pins, a member of @p classes, leaving zero for NULL or None; returns
 *  0 or -1 with an exception set. */
int usearch_py_class_from_object(PyObject* object, char const* field, usearch_py_enum_t const* classes, int* value);

/** A new member of @p classes for @p value, or None for the zero value that means unknown. */
PyObject* usearch_py_class_to_object(usearch_py_enum_t const* classes, int value);

/** Reads the @c size_t at the byte offset @p closure inside @p self, as a report's getters do. */
PyObject* usearch_py_size_getter(PyObject* self, void* closure);

/** One reachability audit, the slot @c health writes it into. */
typedef struct DenseReachability {
    PyObject ob_base;
    usearch_reachability_t reachability;
} DenseReachability;

/** Traversal telemetry a caller passes into a walking verb of any modality to have overwritten. */
typedef struct DenseTraversalStats {
    PyObject ob_base;
    usearch_traversal_stats_t stats;
} DenseTraversalStats;

/** What one refine or reshard did to the graph, the slot the call writes it into. */
typedef struct RefineReport {
    PyObject ob_base;
    usearch_refine_report_t report;
} RefineReport;

/** The draws one @c sample call of any modality wrote into an arena, the slot of its outputs. */
typedef struct Sample {
    PyObject ob_base;
    PyObject* arena;
    uint64_t generation;
    usearch_keys_view_t keys;
    size_t const* entry_ordinals;
    usearch_matches_view_t parents;
    usearch_rows_view_t coordinates;
    size_t written;
} Sample;

/**
 *  @brief Gathers the optional keys @p object names into @p keys, as @c sample reads its shown and
 *      focus keys; None or NULL leaves them empty.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_optional_keys_from_object(PyObject* object, size_t* count, usearch_py_keys_t* keys);

/** A new @c DenseBatch over the @p written entries a cursor step of any modality wrote into
 *  @p arena under @p generation, NULL @p links meaning keys alone; NULL with an exception set. */
PyObject* usearch_py_batch_new(PyObject* arena, uint64_t generation, usearch_keys_view_t const* keys,
                               usearch_keys_tape_view_t const* links, size_t written);

/** A new @c DenseReachability of @p reachability, or NULL with an exception set. */
PyObject* usearch_py_reachability_to_object(usearch_reachability_t const* reachability);

/** A new @c RefineReport of @p report, or NULL with an exception set. */
PyObject* usearch_py_refine_report_to_object(usearch_refine_report_t const* report);

/** Views a whole checkpoint blob, whatever its length; returns 0 or -1 with an exception set. */
int usearch_py_checkpoint_from_object(PyObject* object, usearch_py_buffer_backing_t* backing);

/**
 *  @brief The handle of the @c Executor @p object, refusing anything else and a closed one.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
int usearch_py_executor_from_object(PyObject* object, usearch_executor_t* executor);

/** Reads an optional executor, NULL or @c None running on the calling thread; returns 0 or -1 with
 *  an exception set. */
int usearch_py_optional_executor_from_object(PyObject* object, usearch_executor_t* executor);

/** Raises @c DeviceError when host code may not read the outputs of @p arena; 0, or -1 with an
 *  exception set. Guards every accessor that dereferences an output on the host. */
int usearch_py_refuse_host_read(PyObject* arena);

/** The handle of the @c Arena @p arena, or NULL for none, which the library refuses. */
usearch_arena_t usearch_py_arena_handle(PyObject* arena);

/**
 *  @brief The @c Arena a call through @p receiver writes into: @p object, or, for NULL or None, a
 *      fresh one in RAM, made for the receiver's executor, which only the call's result holds. A
 *      GPU executor's arena given to a call on another raises @c DeviceError.
 *  @return A new reference, or NULL with an exception set.
 */
PyObject* usearch_py_arena_for_call(usearch_py_receiver_t const* receiver, PyObject* object);

/** Holds the @c Arena that @c usearch_py_arena_for_call answers in @p call, stamping the generation
 *  the call makes; 0, or -1 with an exception set. */
int usearch_py_call_hold_arena(usearch_py_receiver_t const* receiver, usearch_py_call_t* call, PyObject* object);

/**
 *  @brief Holds the arena of @p object in @p call and opens its result of @p type over it, which
 *      leads with its arena and generation as @c ArenaBuffer does.
 *  @return The result the library writes into, or NULL with an exception set.
 */
void* usearch_py_call_arena(usearch_py_receiver_t const* receiver, usearch_py_call_t* call, PyObject* object,
                            PyTypeObject* type);

/**
 *  @brief Holds the outputs of the arena @p view reads, a result of any type leading with its arena
 *      and generation, and checks that generation is current, so no call rewinds the memory until
 *      @c usearch_py_view_release.
 *  @return 0, or -1 with a @c ValueError set once a later call took the arena.
 */
int usearch_py_view_hold(PyObject* view);

/** Holds the outputs as @c usearch_py_view_hold does for host code to read @p view under,
 *  refusing memory it may not as @c usearch_py_refuse_host_read does; 0, or -1 raising. */
int usearch_py_view_hold_for_host(PyObject* view);

/** Releases one hold either took on the arena @p view reads. */
void usearch_py_view_release(PyObject* view);

/** Opens the result of @p type, a report the library writes into, as the answer of @p call; NULL
 *  with an exception set. */
void* usearch_py_call_result(usearch_py_call_t* call, PyTypeObject* type);

/** One output a call left in an arena, exported zero-copy, and the base of every such result. */
typedef struct ArenaBuffer {
    PyObject ob_base;

    /** The arena the output lives in, kept alive so the memory outlives every other name for it. */
    PyObject* arena;

    /** The arena's generation the output was made under; any other reads as stale. */
    uint64_t generation;

    /** The rows a call writes into a @c DenseVectors, which hold its dtype and columns; zeroed
     *  for every other output. */
    usearch_rows_view_t rows;

    /** The rows a call wrote into @c rows. */
    size_t count;

    void const* data;
    char const* format;
    Py_ssize_t item_bytes;
    int rank;
    Py_ssize_t shape[3];
    Py_ssize_t strides[3];

    /** Reads of @c __cuda_array_interface__; each counts as an export until the view dies. */
    atomic_size_t cuda_array_interface_reads;
} ArenaBuffer;

/** A ranked run a verb writes into an arena, the slot the library writes its view into. */
typedef struct Matches {
    PyObject ob_base;
    PyObject* arena;
    uint64_t generation;
    usearch_matches_view_t view;

    /** Rows in each output, one per query. */
    size_t queries;
} Matches;

/** The ragged pairs @c multiply or @c maxsim writes into an arena: its view and counts. */
typedef struct DenseProducts {
    PyObject ob_base;
    PyObject* arena;
    uint64_t generation;
    usearch_matches_tape_view_t view;

    /** The left rows or queries, one fewer than the offsets. */
    size_t queries;

    /** Pairs written across them. */
    size_t pairs;

    /** Pairs scored before the bound cut any. */
    size_t required;
} DenseProducts;

/** Answers the @c DenseVectors a call wrote its @c rows and @c count into, laid out for export. */
PyObject* usearch_py_rows_answer(usearch_py_call_t* call);

/**
 *  @brief A result of @p type - @c ArenaBufferType or a subtype - over the C-contiguous @p data a
 *      call wrote inside @p arena, which it keeps alive and views until a later call rewinds it.
 *
 *  Every output exports DLPack; host memory also exports the writable buffer protocol, and device
 *  memory @c __cuda_array_interface__.
 *
 *  @return A new reference, or @c NULL with an exception set.
 */
PyObject* usearch_py_arena_buffer(PyTypeObject* type, PyObject* arena, uint64_t generation, void const* data,
                                  char const* format, Py_ssize_t item_bytes, Py_ssize_t const* shape, int rank);

/**
 *  @brief A @c DenseVectors over the @p count rows a call wrote packed into the @c Arena @p arena.
 *
 *  Kinds a @c memoryview cannot format - the sub-byte and mini-float ones - leave as a
 *  @b (count,row_bytes) run of @c 'B', since a cast to their format would report the wrong extent.
 *
 *  @return A new reference, or NULL with an exception set.
 */
PyObject* usearch_py_rows_new(PyObject* arena, uint64_t generation, usearch_rows_view_t const* rows, size_t count);

/** A new @c Matches over the @p queries a ranked verb wrote into @p arena under @p generation; NULL
 *  with an exception set. */
PyObject* usearch_py_matches_new(PyObject* arena, uint64_t generation, usearch_matches_view_t const* matches,
                                 size_t queries);

/** A new @c DenseProducts over the @p pairs across @p queries left rows or queries @c multiply or
 *  @c maxsim wrote into @p arena, and the pairs it @p required; NULL with an exception set. */
PyObject* usearch_py_products_new(PyObject* arena, uint64_t generation, usearch_matches_tape_view_t const* products,
                                  size_t queries, size_t pairs, size_t required);

/** The list @p read writes, as a new @c str, in a buffer grown until it fits; NULL with an
 *  exception set. */
PyObject* usearch_py_names_to_object(size_t (*read)(char*, size_t));

extern char const doc_device_from_name[];
extern char const doc_getattr[];

PyObject* api_device_from_name(PyObject* self, PyObject* name);
PyObject* api_getattr(PyObject* self, PyObject* name);

#pragma endregion Shared Helpers

#ifdef __cplusplus
}
#endif

#endif // UNUM_USEARCH_PYTHON_LIB_H
