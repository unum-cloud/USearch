/**
 *  @file python/types.c
 *  @author Ash Vardanian
 *  @date August 16, 2026
 *  @brief The CPython vocabulary every modality shares.
 *
 *  Keys, distances, failures, enums, calls and telemetry live here rather than inside any one
 *  modality: a `Key` produced by a dense search is the very object a sequence index will accept,
 *  because there is one definition and one address.
 *
 *  Tensor ingestion lives here too, being the same kind of shared vocabulary: every batch verb of
 *  every modality takes its input the same way, DLPack first, PEP 3118 second and
 *  @c __array_interface__ third, so frameworks whose exotic dtypes the buffer protocol cannot
 *  spell - a @c bf16 TensorFlow tensor raises "cannot include dtype 'E' in a buffer" - still reach
 *  an index without a NumPy round-trip. The fallback synthesizes a @c Py_buffer over storage the
 *  caller already owns, so neither path allocates.
 */
#include "lib.h" // `usearch_py_raise`, `usearch_py_size_getter` - errors & the reports' fields

#include "dlpack.h" // `DLManagedTensorVersioned` - the official header, vendored byte-identical in every engine
#include "usearch/arrow_abi.h" // `ArrowArray`, `ArrowDeviceArray` - Arrow's C interfaces, vendored alike

/** One dtype, the spellings the ecosystem gives it, and how it packs in memory. */
typedef struct dtype_naming_t {

    /** The kind this row describes; @c usearch_dtype_name spells it. */
    usearch_dtype_t kind;

    /** The NumPy array-interface spelling, or NULL when none exists. */
    char const* numpy_typestr;

    /** The PEP 3118 format string, or NULL when none exists. */
    char const* buffer_typestr;

    /** Logical scalars per storage unit; one for byte-wide kinds. */
    unsigned char values_packed;

    /** Bytes one storage unit occupies. */
    unsigned char unit_bytes;
} dtype_naming_t;

/** One Arrow column moved out of its exporter: its schema, every chunk, and the rows several chunks
 *  gathered into. */
typedef struct arrow_column_t {
    struct ArrowSchema schema;
    struct ArrowArray* chunks;
    size_t chunks_count;
    void* gathered;

    /** Where every chunk's buffers live, @c ARROW_DEVICE_CPU for a host export. */
    ArrowDeviceType device_type;
} arrow_column_t;

/** A 128-bit entry identity, rendered as a lowercase dashed UUID. */
typedef struct Key {
    PyObject ob_base;
    usearch_key_t key;
} Key;

/** A batch predicate: a handler answering many keys in one call, and the cost deciding how many. */
typedef struct Batch {
    PyObject ob_base;

    /** The callable taking the keys and the admissions to write, held. */
    PyObject* handler;

    /** How costly one call of @c handler is, fixed at construction. */
    usearch_predicate_cost_t cost;
} Batch;

_Static_assert(sizeof(usearch_admission_t) == sizeof(unsigned int), "admissions cross as an 'I' memoryview");

/** The rank of a ranked run's keys, queries by columns by sixteen bytes, and so of every output in
 *  an arena. */
enum { arena_buffer_max_rank_k = 3 };

/** What a DLPack capsule over an @c ArenaBuffer owns: the tensor, its extents, and the buffer,
 *  whose arena stays alive until the consumer deletes the tensor. */
typedef struct arena_buffer_dlpack_t {
    union {
        DLManagedTensor legacy;
        DLManagedTensorVersioned versioned;
    } managed;
    int64_t shape[arena_buffer_max_rank_k];
    int64_t strides[arena_buffer_max_rank_k];
    ArenaBuffer* owner;

    /** The stream the consumer's kernels read the tensor on, which the arena's stream follows
     *  before the hold is released, or NULL when the consumer named none. */
    void* consumer_stream;

    /** The next export on the arena's @c unfollowed stack, once this one waits there. */
    struct arena_buffer_dlpack_t* next;
} arena_buffer_dlpack_t;

/** What one node of an export holds beside the library's own pin: the release it stands in for, and
 *  the @c Arena, so its memory and executor outlive every node a consumer may move out. */
typedef struct arrow_hold_t {
    void (*release)(struct ArrowArray*);
    void* private_data;
    PyObject* arena;
} arrow_hold_t;

/** The root of a compacted schema and the child it moved out of the library's export. */
typedef struct arrow_compacted_schema_t {
    struct ArrowSchema match;
    struct ArrowSchema* children[1];
} arrow_compacted_schema_t;

/** What a one-chunk stream keeps: the result, and whether its chunk left. */
typedef struct arrow_stream_state_t {
    PyObject* output;
    int finished;
} arrow_stream_state_t;

#pragma region Failures

PyObject* ErrorType = NULL;

/** The class each failing status raises, indexed by status; success and deferred never raise. */
static PyObject* status_error_types[usearch_status_invalid_argument_k + 1];

int usearch_py_raise(usearch_status_t status, char const* format, ...) {
    // A status this specific supersedes whatever the caller was holding.
    PyErr_Clear();
    PyObject* type = (size_t)status < usearch_py_table_size_(status_error_types) ? status_error_types[status] : NULL;
    if (!type) {
        status = usearch_status_internal_k;
        type = status_error_types[status];
    }
    va_list arguments;
    va_start(arguments, format);
    PyObject* const message = PyUnicode_FromFormatV(format ? format : "", arguments);
    va_end(arguments);
    if (!message) return -1;

    PyObject* const member = usearch_py_enum_to_object(&usearch_py_status, (int)status);
    PyObject* const instance = member ? PyObject_CallFunctionObjArgs(type, member, message, NULL) : NULL;
    Py_XDECREF(member);
    Py_DECREF(message);
    if (!instance) return -1;
    PyErr_SetObject(type, instance); // chains what a `with` block raised before its exit failed too
    Py_DECREF(instance);
    return -1;
}

int usearch_py_raise_on_outcome(usearch_outcome_t const* outcome) {
    if (outcome->status == usearch_status_success_k) return 0;
    return usearch_py_raise(outcome->status, "%s", outcome->message ? outcome->message : "");
}

int usearch_py_dict_steal_item(PyObject* dict, char const* key, PyObject* value) {
    if (!value) return -1;
    int const stored = PyDict_SetItemString(dict, key, value);
    Py_DECREF(value);
    return stored;
}

int usearch_py_raise_from_cause(PyObject* kind, char const* format, ...) {
    PyObject* const cause = PyErr_GetRaisedException();
    va_list arguments;
    va_start(arguments, format);
    PyObject* const message = PyUnicode_FromFormatV(format, arguments);
    va_end(arguments);
    if (!message) {
        Py_XDECREF(cause);
        return -1;
    }

    PyErr_SetObject(kind, message);
    Py_DECREF(message);
    if (cause) {
        // Both setters steal, so the cause needs a second reference before it is handed over twice.
        PyObject* const raised = PyErr_GetRaisedException();
        PyException_SetCause(raised, Py_NewRef(cause));
        PyException_SetContext(raised, cause);
        PyErr_SetRaisedException(raised);
    }
    return -1;
}

static char const doc_Error[] =                                                                //
    "Error(status, message, /)\n"                                                              //
    "\n"                                                                                       //
    "The base of every failure the library reports. Each status shared with the C API\n"       //
    "raises a subclass of its own, such as `ShapeMismatchError`, so a caller catches one\n"    //
    "fault by its type or every fault here. A subclass also derives the built-in that names\n" //
    "the same fault, so `except ValueError` still catches a `ShapeMismatchError`. A failure\n" //
    "caught before the boundary raises the class the engine would have raised for it.\n"       //
    "\n"                                                                                       //
    "Args:\n"                                                                                  //
    "  status (Status): The failure, such as `Status.SHAPE_MISMATCH`.\n"                       //
    "  message (str): The detail the status cannot hold.\n"                                    //
    "\n"                                                                                       //
    "Example:\n"                                                                               //
    "  >>> error = usearch.Error(usearch.Status.READ_ONLY, \"a view\")\n"                      //
    "  >>> error.status, error.message, str(error)\n"                                          //
    "  (<Status.READ_ONLY: 6>, 'a view', 'READ_ONLY: a view')";

static PyObject* Error_get_status(PyObject* self, void* closure) {
    PyObject* const args = PyException_GetArgs(self);
    PyObject* const status = Py_NewRef(args && PyTuple_Size(args) >= 1 ? PyTuple_GetItem(args, 0) : Py_None);
    Py_XDECREF(args);
    return status;
}

static PyObject* Error_get_message(PyObject* self, void* closure) {
    PyObject* const args = PyException_GetArgs(self);
    PyObject* const message = Py_NewRef(args && PyTuple_Size(args) >= 2 ? PyTuple_GetItem(args, 1) : Py_None);
    Py_XDECREF(args);
    return message;
}

static PyObject* Error_text(PyObject* self) {
    PyObject* const args = PyException_GetArgs(self);
    if (!args || PyTuple_Size(args) != 2) {
        PyObject* const text = PyObject_Str(args ? args : Py_None);
        Py_XDECREF(args);
        return text;
    }
    PyObject* const status = PyTuple_GetItem(args, 0);
    PyObject* const name = PyLong_Check(status) ? PyObject_GetAttrString(status, "name") : NULL;
    if (!name) PyErr_Clear();
    PyObject* const text = PyUnicode_FromFormat("%S: %S", name ? name : status, PyTuple_GetItem(args, 1));
    Py_XDECREF(name);
    Py_DECREF(args);
    return text;
}

/** Collects through @c RuntimeError, visiting the heap type every instance holds. */
static int Error_traverse(PyObject* self, visitproc visit, void* arg) {
    Py_VISIT(Py_TYPE(self));
    return ((traverseproc)PyType_GetSlot((PyTypeObject*)PyExc_RuntimeError, Py_tp_traverse))(self, visit, arg);
}

/** Frees through @c RuntimeError, which leaves the reference to the heap type to this one. */
static void Error_dealloc(PyObject* self) {
    PyTypeObject* const type = Py_TYPE(self);
    ((destructor)PyType_GetSlot((PyTypeObject*)PyExc_RuntimeError, Py_tp_dealloc))(self);
    Py_DECREF(type);
}

static PyGetSetDef Error_getset[] = {
    {"status", Error_get_status, NULL, "The `Status` of the failure.", NULL},
    {"message", Error_get_message, NULL, "The detail of the failure.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyType_Slot Error_slots[] = {
    {Py_tp_doc, (void*)doc_Error},         {Py_tp_str, (void*)Error_text}, {Py_tp_traverse, (void*)Error_traverse},
    {Py_tp_dealloc, (void*)Error_dealloc}, {Py_tp_getset, Error_getset},   {0, NULL},
};

static PyType_Spec Error_spec = {
    .name = "usearch.Error",
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = Error_slots,
};

int usearch_py_register_error_types(PyObject* module) {
    /*  One failing status, the dotted name of the class it raises, the built-in it also subclasses, and its doc.
     *  Not static: Windows imports `PyExc_*` from the Python DLL, so their addresses are no constant initializers. */
    struct {
        usearch_status_t status;
        char const* name;

        /** NULL when no built-in names the fault. */
        PyObject** builtin;
        char const* doc;
    } const status_errors[] = {
        {usearch_status_out_of_memory_k, "usearch.OutOfMemoryError", &PyExc_MemoryError,
         "An allocation or reservation could not be satisfied."},
        {usearch_status_shape_mismatch_k, "usearch.ShapeMismatchError", &PyExc_ValueError,
         "Dimensionality or row counts disagree."},
        {usearch_status_unsupported_layout_k, "usearch.UnsupportedLayoutError", &PyExc_ValueError,
         "A stride or packing the engine cannot traverse."},
        {usearch_status_unknown_kind_k, "usearch.UnknownKindError", &PyExc_ValueError,
         "A dtype, metric, or residency this build does not know."},
        {usearch_status_read_only_k, "usearch.ReadOnlyError", NULL,
         "A mutating verb on a handle that serves its checkpoint in place."},
        {usearch_status_io_k, "usearch.InputOutputError", &PyExc_OSError,
         "A file could not be opened, read, written, or parsed."},
        {usearch_status_device_k, "usearch.DeviceError", NULL,
         "A device could not be selected, or its memory could not be claimed."},
        {usearch_status_malformed_k, "usearch.MalformedError", &PyExc_ValueError,
         "A representation could not be decoded - a key, a buffer, a checkpoint."},
        {usearch_status_internal_k, "usearch.InternalError", NULL,
         "The library reported neither success nor a failure - a defect."},
        {usearch_status_overflow_k, "usearch.CapacityOverflowError", &PyExc_OverflowError,
         "A hard design ceiling was reached; a smaller request cannot help."},
        {usearch_status_uninitialized_k, "usearch.UninitializedError", NULL,
         "The verb needs a prior successful reservation that never happened."},
        {usearch_status_config_mismatch_k, "usearch.ConfigMismatchError", &PyExc_ValueError,
         "The request contradicts an already-frozen configuration."},
        {usearch_status_contended_k, "usearch.ContendedError", &PyExc_BufferError,
         "An executor, an arena, or a walk is serving another call, or an arena's outputs are still held."},
        {usearch_status_cancelled_k, "usearch.CancelledError", NULL,
         "A progress handler stopped the call, which published nothing."},
        {usearch_status_unsupported_k, "usearch.UnsupportedError", &PyExc_NotImplementedError,
         "This residency does not implement the verb; pick another residency."},
        {usearch_status_invalid_argument_k, "usearch.InvalidArgumentError", &PyExc_ValueError,
         "An argument breaks the verb's contract."},
    };

    ErrorType = PyType_FromModuleAndSpec(module, &Error_spec, PyExc_RuntimeError);
    if (!ErrorType || PyModule_AddObjectRef(module, "Error", ErrorType) < 0) return -1;
    for (size_t row = 0; row != usearch_py_table_size_(status_errors); ++row) {
        PyObject* const bases = status_errors[row].builtin ? PyTuple_Pack(2, ErrorType, *status_errors[row].builtin)
                                                           : Py_NewRef(ErrorType);
        if (!bases) return -1;
        PyObject* const type = PyErr_NewExceptionWithDoc(status_errors[row].name, (char*)status_errors[row].doc, bases,
                                                         NULL);
        Py_DECREF(bases);
        if (!type) return -1;
        status_error_types[status_errors[row].status] = type;
        if (PyModule_AddObjectRef(module, status_errors[row].name + sizeof("usearch.") - 1, type) < 0) return -1;
    }
    return 0;
}

#pragma endregion Failures

#pragma region Enums

static char const* spell_status(int value) { return usearch_status_name((usearch_status_t)value); }
static char const* spell_mood(int value) { return usearch_mood_name((usearch_mood_t)value); }
static char const* spell_dense_metric(int value) { return usearch_dense_metric_name((usearch_dense_metric_t)value); }
static char const* spell_dtype(int value) { return usearch_dtype_name((usearch_dtype_t)value); }
static char const* spell_residency(int value) { return usearch_residency_name((usearch_residency_t)value); }
static char const* spell_traversal(int value) { return usearch_traversal_name((usearch_traversal_t)value); }
static char const* spell_cpu_class(int value) { return usearch_cpu_class_name((usearch_cpu_class_t)value); }
static char const* spell_gpu_class(int value) { return usearch_gpu_class_name((usearch_gpu_class_t)value); }
static char const* spell_nvme_class(int value) { return usearch_nvme_class_name((usearch_nvme_class_t)value); }
static char const* spell_sequence_metric(int value) {
    return usearch_sequence_metric_name((usearch_sequence_metric_t)value);
}
static char const* spell_shapes_metric(int value) { return usearch_shapes_metric_name((usearch_shapes_metric_t)value); }

static char const* spell_geospatial_relation(int value) {
    return usearch_geospatial_relation_name((usearch_geospatial_relation_t)value);
}

static char const* spell_refine_verdict(int value) {
    return usearch_refine_verdict_name((usearch_refine_verdict_t)value);
}

static char const* spell_gpu_vendor(int value) { return usearch_gpu_vendor_name((usearch_gpu_vendor_t)value); }

static char const* spell_phase(int value) { return usearch_phase_name((usearch_phase_t)value); }
static char const* spell_predicate_cost(int value) {
    return usearch_predicate_cost_name((usearch_predicate_cost_t)value);
}

usearch_py_enum_t usearch_py_status = {"Status", usearch_status_success_k, usearch_status_invalid_argument_k,
                                       spell_status, NULL};
usearch_py_enum_t usearch_py_mood = {"Mood", usearch_mood_parked_k, usearch_mood_spinning_k, spell_mood, NULL};
usearch_py_enum_t usearch_py_dense_metric = {"DenseMetric", usearch_dense_metric_inner_k,
                                             usearch_dense_metric_jaccard_k, spell_dense_metric, NULL};
usearch_py_enum_t usearch_py_dtype = {"DType", usearch_dtype_f64_k, usearch_dtype_nvfp4_k, spell_dtype, NULL};
usearch_py_enum_t usearch_py_residency = {"Residency", usearch_residency_ram_k, usearch_residency_nvme_k,
                                          spell_residency, NULL};
usearch_py_enum_t usearch_py_traversal = {"Traversal", usearch_traversal_walk_k, usearch_traversal_scan_k,
                                          spell_traversal, NULL};

/** Classes keep their registry values forever, leaving holes where this build lacks one. */
usearch_py_enum_t usearch_py_cpu_class = {"CPUClass", usearch_cpu_class_serial_k, UINT8_MAX, spell_cpu_class, NULL};
usearch_py_enum_t usearch_py_gpu_class = {"GPUClass", usearch_gpu_class_nvidia_ampere_k, UINT8_MAX, spell_gpu_class,
                                          NULL};
usearch_py_enum_t usearch_py_nvme_class = {"NVMEClass", usearch_nvme_class_posix_k, usearch_nvme_class_windows_ioring_k,
                                           spell_nvme_class, NULL};
usearch_py_enum_t usearch_py_sequence_metric = {"SequenceMetric", usearch_sequence_metric_protein_alignment_k,
                                                usearch_sequence_metric_utf8_containment_k, spell_sequence_metric,
                                                NULL};
usearch_py_enum_t usearch_py_shapes_metric = {"ShapesMetric", usearch_shapes_metric_chamfer_k,
                                              usearch_shapes_metric_rna_superposition_k, spell_shapes_metric, NULL};
usearch_py_enum_t usearch_py_geospatial_relation = {"GeospatialRelation", usearch_geospatial_relation_near_k,
                                                    usearch_geospatial_relation_seen_k, spell_geospatial_relation,
                                                    NULL};
usearch_py_enum_t usearch_py_refine_verdict = {"RefineVerdict", usearch_refine_verdict_none_k,
                                               usearch_refine_verdict_stopped_k, spell_refine_verdict, NULL};
usearch_py_enum_t usearch_py_gpu_vendor = {"GPUVendor", usearch_gpu_vendor_nvidia_k, usearch_gpu_vendor_apple_k,
                                           spell_gpu_vendor, NULL};
usearch_py_enum_t usearch_py_phase = {"Phase", usearch_phase_none_k, usearch_phase_done_k, spell_phase, NULL};
usearch_py_enum_t usearch_py_predicate_cost = {"PredicateCost", usearch_predicate_cost_cheap_k,
                                               usearch_predicate_cost_expensive_k, spell_predicate_cost, NULL};

/** The C spelling of @p value, or NULL when C names no member by it. */
static char const* enum_spelling(usearch_py_enum_t const* mirrored, long value) {
    if (value < mirrored->first || value > mirrored->last) return NULL;
    char const* const spelled = mirrored->spell((int)value);
    if (!spelled || strcmp(spelled, "unknown") == 0 || strcmp(spelled, "unrecognized") == 0) return NULL;
    return spelled;
}

/** Builds the class of @p mirrored by calling @p int_enum with @p keywords, members in value order. */
static int enum_register(PyObject* module, PyObject* int_enum, PyObject* keywords, usearch_py_enum_t* mirrored) {
    PyObject* members = PyDict_New();
    for (long value = mirrored->first; members && value <= mirrored->last; ++value) {
        char const* const spelled = enum_spelling(mirrored, value);
        if (!spelled) continue;
        char member_name[32];
        size_t length = 0;
        for (; spelled[length] && length + 1 != sizeof(member_name); ++length) {
            char const letter = spelled[length];
            member_name[length] = letter == '-'                    ? '_'
                                  : letter >= 'a' && letter <= 'z' ? (char)(letter - 'a' + 'A')
                                                                   : letter;
        }
        member_name[length] = '\0';
        if (usearch_py_dict_steal_item(members, member_name, PyLong_FromLong(value)) != 0) Py_CLEAR(members);
    }
    PyObject* const name = members ? PyUnicode_FromString(mirrored->name) : NULL;
    PyObject* const arguments = name ? PyTuple_Pack(2, name, members) : NULL;
    mirrored->type = arguments ? PyObject_Call(int_enum, arguments, keywords) : NULL;
    Py_XDECREF(arguments);
    Py_XDECREF(name);
    Py_XDECREF(members);
    return mirrored->type ? PyModule_AddObjectRef(module, mirrored->name, mirrored->type) : -1;
}

int usearch_py_register_enums(PyObject* module) {
    usearch_py_enum_t* const mirrored[] = {
        &usearch_py_status,          &usearch_py_mood,          &usearch_py_dense_metric,
        &usearch_py_dtype,           &usearch_py_residency,     &usearch_py_traversal,
        &usearch_py_cpu_class,       &usearch_py_gpu_class,     &usearch_py_nvme_class,
        &usearch_py_sequence_metric, &usearch_py_shapes_metric, &usearch_py_geospatial_relation,
        &usearch_py_refine_verdict,  &usearch_py_phase,         &usearch_py_predicate_cost,
        &usearch_py_gpu_vendor};
    PyObject* const enum_module = PyImport_ImportModule("enum");
    PyObject* const int_enum = enum_module ? PyObject_GetAttrString(enum_module, "IntEnum") : NULL;
    PyObject* keywords = int_enum ? PyDict_New() : NULL;
    if (keywords && usearch_py_dict_steal_item(keywords, "module", PyUnicode_FromString("usearch")) != 0)
        Py_CLEAR(keywords);
    int registered = keywords ? 0 : -1;
    for (size_t row = 0; registered == 0 && row != usearch_py_table_size_(mirrored); ++row)
        registered = enum_register(module, int_enum, keywords, mirrored[row]);
    Py_XDECREF(keywords);
    Py_XDECREF(int_enum);
    Py_XDECREF(enum_module);
    return registered;
}

int usearch_py_enum_from_object(PyObject* object, char const* field, usearch_py_enum_t const* mirrored, int* value) {
    if (!PyLong_Check(object) || PyBool_Check(object)) {
        PyErr_Format(PyExc_TypeError, "the '%s' option takes a usearch.%s, got %S", field, mirrored->name,
                     Py_TYPE(object));
        return -1;
    }
    int overflow = 0;
    long const read = PyLong_AsLongAndOverflow(object, &overflow);
    if (read == -1 && PyErr_Occurred()) return -1;
    if (overflow || read < INT_MIN || read > INT_MAX)
        return PyErr_Format(PyExc_OverflowError, "the '%s' option is past a C int", field), -1;
    *value = (int)read;
    return 0;
}

PyObject* usearch_py_enum_to_object(usearch_py_enum_t const* mirrored, int value) {
    PyObject* const integer = PyLong_FromLong(value);
    PyObject* const member = integer ? PyObject_CallOneArg(mirrored->type, integer) : NULL;
    Py_XDECREF(integer);
    return member;
}

#pragma endregion Enums

#pragma region DType Names

/** Ordered by shrinking dynamic range - floats widest exponent first, then signed
 *  integers descending, then unsigned - the order every dtype-indexed list in the
 *  project takes. */
static dtype_naming_t const dtype_namings[] = {
    {usearch_dtype_f64_k, "<f8", "d", 1, 8},    {usearch_dtype_f32_k, "<f4", "f", 1, 4},
    {usearch_dtype_bf16_k, "<V2", NULL, 1, 2},  {usearch_dtype_f16_k, "<f2", "e", 1, 2},
    {usearch_dtype_e5m2_k, "|V1", NULL, 1, 1},  {usearch_dtype_e4m3_k, "|V1", NULL, 1, 1},
    {usearch_dtype_e3m2_k, "|V1", NULL, 1, 1},  {usearch_dtype_e2m3_k, "|V1", NULL, 1, 1},
    {usearch_dtype_i32_k, "<i4", "i", 1, 4},    {usearch_dtype_i8_k, "|i1", "b", 1, 1},
    {usearch_dtype_i4x2_k, "|V1", NULL, 2, 1},  {usearch_dtype_u8_k, "|u1", "B", 1, 1},
    {usearch_dtype_u4x2_k, "|V1", NULL, 2, 1},  {usearch_dtype_u1x8_k, "|V1", "?", 8, 1},
    {usearch_dtype_nvfp4_k, NULL, NULL, 16, 9},
};

/** The dtype names an `__array_interface__` exporter reports, resolved after the table. */
static struct {
    char const* name;
    usearch_dtype_t kind;
} const dtype_aliases[] = {
    {"float64", usearch_dtype_f64_k}, {"float32", usearch_dtype_f32_k}, {"bfloat16", usearch_dtype_bf16_k},
    {"float16", usearch_dtype_f16_k}, {"int32", usearch_dtype_i32_k},   {"int8", usearch_dtype_i8_k},
    {"uint8", usearch_dtype_u8_k},    {"bool", usearch_dtype_u1x8_k},
};

static dtype_naming_t const* dtype_naming(usearch_dtype_t kind) {
    for (size_t naming_index = 0; naming_index != usearch_py_table_size_(dtype_namings); ++naming_index)
        if (dtype_namings[naming_index].kind == kind) return &dtype_namings[naming_index];
    return NULL;
}

static int same_string_sized(char const* input, Py_ssize_t input_length, char const* literal) {
    size_t const literal_length = strlen(literal);
    return (size_t)input_length == literal_length && memcmp(input, literal, literal_length) == 0;
}

usearch_dtype_t usearch_py_dtype_from_spelling(char const* name, Py_ssize_t length) {
    if (!name || length <= 0) return usearch_dtype_unknown_k;
    // The canonical spellings belong to the library, so only what the ecosystem adds is
    // resolved here. A kind this table cannot lay out is no answer, whatever the library said.
    usearch_bytes_view_t const spelling = {(uint8_t const*)name, (size_t)length};
    usearch_dtype_t canonical = usearch_dtype_unknown_k;
    if (usearch_dtype_from_name(spelling, &canonical) == usearch_status_success_k && dtype_naming(canonical))
        return canonical;
    for (size_t naming_index = 0; naming_index != usearch_py_table_size_(dtype_namings); ++naming_index) {
        dtype_naming_t const* const naming = &dtype_namings[naming_index];
        if (naming->buffer_typestr && same_string_sized(name, length, naming->buffer_typestr)) return naming->kind;
        if (naming->numpy_typestr && same_string_sized(name, length, naming->numpy_typestr)) return naming->kind;
    }
    for (size_t alias_index = 0; alias_index != usearch_py_table_size_(dtype_aliases); ++alias_index)
        if (same_string_sized(name, length, dtype_aliases[alias_index].name)) return dtype_aliases[alias_index].kind;
    return usearch_dtype_unknown_k;
}

size_t usearch_py_dtype_row_bytes(usearch_dtype_t kind, size_t columns) {
    dtype_naming_t const* const naming = dtype_naming(kind);
    if (!naming) return 0;
    size_t const units = usearch_py_divide_round_up_(columns, naming->values_packed);
    return units * naming->unit_bytes;
}

char const* usearch_py_dtype_buffer_format(usearch_dtype_t kind) {
    dtype_naming_t const* const naming = dtype_naming(kind);
    return naming && naming->values_packed == 1 ? naming->buffer_typestr : NULL;
}

int usearch_py_dtype_from_object(PyObject* object, char const* field, usearch_dtype_t* kind) {
    *kind = usearch_dtype_unknown_k;
    if (!object || object == Py_None) return 0;
    int value = usearch_dtype_unknown_k;
    if (usearch_py_enum_from_object(object, field, &usearch_py_dtype, &value) != 0) return -1;
    *kind = (usearch_dtype_t)value;
    return 0;
}

#pragma endregion DType Names

#pragma region Buffer Acquisition

/**
 *  @brief Clears an exporter's refusal to export, the one failure a fallback may replace.
 *  @return 1 when the raised exception was a refusal and is gone, 0 when it is a real failure and stays.
 *
 *  NumPy refuses a dtype the protocol cannot spell with a @c ValueError, which is what the
 *  @c __array_interface__ fallback exists for; a @c KeyboardInterrupt or @c MemoryError must survive.
 */
static int buffer_refusal_cleared(void) {
    if (!PyErr_ExceptionMatches(PyExc_TypeError) && !PyErr_ExceptionMatches(PyExc_BufferError) &&
        !PyErr_ExceptionMatches(PyExc_ValueError))
        return 0;
    PyErr_Clear();
    return 1;
}

/**
 *  @brief Synthesizes a @c Py_buffer from @c __array_interface__ when PEP 3118 refuses.
 *  @return 1 when the fallback produced a buffer, 0 when the object has no interface.
 */
static int buffer_via_array_interface(PyObject* object, usearch_py_buffer_backing_t* backing) {
    PyObject* const array_interface = PyObject_GetAttrString(object, "__array_interface__");
    if (!array_interface) {
        PyErr_Clear();
        return 0;
    }
    if (!PyDict_Check(array_interface)) {
        Py_DECREF(array_interface);
        return 0;
    }

    PyObject* const data_tuple = PyDict_GetItemString(array_interface, "data");
    if (!data_tuple || !PyTuple_Check(data_tuple) || PyTuple_GET_SIZE(data_tuple) < 1) {
        Py_DECREF(array_interface);
        PyErr_SetString(PyExc_TypeError, "__array_interface__['data'] must be a tuple of (pointer, readonly)");
        return 0;
    }
    void* const data = PyLong_AsVoidPtr(PyTuple_GET_ITEM(data_tuple, 0));
    if (!data && PyErr_Occurred()) {
        Py_DECREF(array_interface);
        return 0;
    }
    int readonly = 0;
    if (PyTuple_GET_SIZE(data_tuple) > 1) {
        readonly = PyObject_IsTrue(PyTuple_GET_ITEM(data_tuple, 1));
        if (readonly < 0) {
            Py_DECREF(array_interface);
            return 0;
        }
    }

    PyObject* const shape_object = PyDict_GetItemString(array_interface, "shape");
    if (!shape_object || !PyTuple_Check(shape_object)) {
        Py_DECREF(array_interface);
        PyErr_SetString(PyExc_TypeError, "__array_interface__['shape'] must be a tuple");
        return 0;
    }
    Py_ssize_t const rank = PyTuple_GET_SIZE(shape_object);
    if (rank < 1 || rank > usearch_py_max_rank_k) {
        Py_DECREF(array_interface);
        usearch_py_raise(usearch_status_shape_mismatch_k, "expected a vector or a matrix, got rank %zd", rank);
        return 0;
    }
    for (Py_ssize_t axis = 0; axis != rank; ++axis) {
        backing->shape[axis] = PyLong_AsSsize_t(PyTuple_GET_ITEM(shape_object, axis));
        if (backing->shape[axis] == -1 && PyErr_Occurred()) {
            Py_DECREF(array_interface);
            return 0;
        }
    }

    // The exporter's own dtype name is richer than the typestring, so ask for it first.
    usearch_dtype_t kind = usearch_dtype_unknown_k;
    PyObject* const dtype_attribute = PyObject_GetAttrString(object, "dtype");
    if (dtype_attribute) {
        PyObject* const name_attribute = PyObject_GetAttrString(dtype_attribute, "name");
        if (name_attribute) {
            Py_ssize_t name_length = 0;
            char const* const name = PyUnicode_AsUTF8AndSize(name_attribute, &name_length);
            if (name) kind = usearch_py_dtype_from_spelling(name, name_length);
            Py_DECREF(name_attribute);
        }
        PyErr_Clear();
        Py_DECREF(dtype_attribute);
    }
    else { PyErr_Clear(); }

    if (kind == usearch_dtype_unknown_k) {
        PyObject* const typestr_object = PyDict_GetItemString(array_interface, "typestr");
        if (typestr_object) {
            Py_ssize_t typestr_length = 0;
            char const* const typestr = PyUnicode_AsUTF8AndSize(typestr_object, &typestr_length);
            if (typestr) kind = usearch_py_dtype_from_spelling(typestr, typestr_length);
            PyErr_Clear();
        }
    }
    dtype_naming_t const* const naming = dtype_naming(kind);
    if (!naming) {
        Py_DECREF(array_interface);
        usearch_py_raise(usearch_status_unknown_kind_k, "__array_interface__ names no dtype this build knows");
        return 0;
    }
    Py_ssize_t const item_bytes = (Py_ssize_t)naming->unit_bytes;

    PyObject* const strides_object = PyDict_GetItemString(array_interface, "strides");
    if (strides_object && PyTuple_Check(strides_object) && PyTuple_GET_SIZE(strides_object) == rank) {
        for (Py_ssize_t axis = 0; axis != rank; ++axis) {
            backing->strides[axis] = PyLong_AsSsize_t(PyTuple_GET_ITEM(strides_object, axis));
            if (backing->strides[axis] == -1 && PyErr_Occurred()) {
                Py_DECREF(array_interface);
                return 0;
            }
        }
    }
    else {
        Py_ssize_t stride = item_bytes;
        for (Py_ssize_t axis = rank - 1; axis >= 0; --axis) {
            backing->strides[axis] = stride;
            stride *= backing->shape[axis];
        }
    }
    Py_DECREF(array_interface);

    Py_buffer* const buffer = &backing->buffer;
    memset(buffer, 0, sizeof(*buffer));
    buffer->buf = data;
    buffer->readonly = readonly;
    buffer->itemsize = item_bytes;
    buffer->format = (char*)(naming->buffer_typestr ? naming->buffer_typestr : naming->numpy_typestr);
    buffer->ndim = (int)rank;
    buffer->len = item_bytes;
    for (Py_ssize_t axis = 0; axis != rank; ++axis) buffer->len *= backing->shape[axis];
    buffer->shape = backing->shape;
    buffer->strides = backing->strides;
    // `PyBuffer_Release` becomes a no-op with no exporter, so the reference below is what keeps
    // the memory alive - a temporary exporter would otherwise die while the call is deferred.
    buffer->obj = NULL;
    backing->synthesized_owner = Py_NewRef(object);
    return 1;
}

/**
 *  @brief Acquires a strided, formatted buffer over @p object by whichever route works.
 *  @return 0 on success, -1 with an exception set otherwise.
 */
static int buffer_from_object(PyObject* object, usearch_py_buffer_backing_t* backing) {
    backing->synthesized_owner = NULL;
    if (PyObject_GetBuffer(object, &backing->buffer, PyBUF_STRIDES | PyBUF_FORMAT) == 0) return 0;
    if (!buffer_refusal_cleared()) return -1;
    if (buffer_via_array_interface(object, backing)) return 0;
    if (!PyErr_Occurred())
        PyErr_SetString(PyExc_TypeError, "expected an object supporting the buffer protocol or __array_interface__");
    return -1;
}

void usearch_py_buffer_release(usearch_py_buffer_backing_t* backing) {
    PyBuffer_Release(&backing->buffer);
    Py_CLEAR(backing->synthesized_owner);
}

int usearch_py_executor_follow_and_drain(usearch_executor_t executor, void* event, void* stream) {
    if (!executor)
        return usearch_py_raise(usearch_status_unsupported_k, "data still being produced needs a GPU executor to wait");
    usearch_outcome_t outcome = {0};
    usearch_executor_follow_t follow = {.executor = executor,
                                        .position = 0,
                                        .event = event,
                                        .stream = stream,
                                        .outcome = &outcome};
    usearch_executor_drain_t drain = {.executor = executor, .outcome = &outcome, .mood = usearch_mood_parked_k};
    Py_BEGIN_ALLOW_THREADS;
    usearch_executor_follow(&follow);
    if (outcome.status == usearch_status_success_k) usearch_executor_drain(&drain);
    Py_END_ALLOW_THREADS;
    return usearch_py_raise_on_outcome(&outcome);
}

#pragma region Arrow Inputs

/** The capsule's name an Arrow column held for one call travels under. */
static char const arrow_column_name[] = "usearch.arrow_column";

static void arrow_column_release_chunks(arrow_column_t* column) {
    for (size_t chunk = 0; chunk != column->chunks_count; ++chunk)
        if (column->chunks[chunk].release) column->chunks[chunk].release(&column->chunks[chunk]);
}

static void arrow_column_free(PyObject* capsule) {
    arrow_column_t* const column = (arrow_column_t*)PyCapsule_GetPointer(capsule, arrow_column_name);
    arrow_column_release_chunks(column);
    if (column->schema.release) column->schema.release(&column->schema);
    PyMem_Free(column->chunks);
    PyMem_Free(column->gathered);
    PyMem_Free(column);
}

/** Whether the host reads memory Arrow places on @p device_type in place. */
static int arrow_host_readable(ArrowDeviceType device_type) {
    return device_type == ARROW_DEVICE_CPU || device_type == ARROW_DEVICE_CUDA_HOST ||
           device_type == ARROW_DEVICE_ROCM_HOST || device_type == ARROW_DEVICE_CUDA_MANAGED;
}

/**
 *  @brief Admits one device chunk into @p column: Metal is refused until its exchange lands, and a
 *      producer still writing is followed by @p executor and waited for from the host.
 *  @return 0, or -1 with an exception set.
 */
static int arrow_column_admit(struct ArrowDeviceArray const* device_array, usearch_executor_t executor,
                              arrow_column_t* column) {
    if (device_array->device_type == ARROW_DEVICE_METAL)
        return usearch_py_raise(usearch_status_unsupported_k, "Metal exchange through Arrow is not supported yet");
    if (column->chunks_count && device_array->device_type != column->device_type)
        return usearch_py_raise(usearch_status_device_k, "the Arrow stream moves between devices");
    column->device_type = device_array->device_type;
    return device_array->sync_event ? usearch_py_executor_follow_and_drain(executor, device_array->sync_event, NULL)
                                    : 0;
}

/**
 *  @brief Calls @p name of @p self with up to two positional arguments, NULL ones left out.
 *  @return A new reference, or NULL with an exception set.
 */
static PyObject* method_call(PyObject* self, char const* name, PyObject* first, PyObject* second) {
    PyObject* const method = PyUnicode_InternFromString(name);
    if (!method) return NULL;
    PyObject* const arguments[3] = {self, first, second};
    size_t const count = 1 + (first != NULL) + (second != NULL);
    PyObject* const result = PyObject_VectorcallMethod(method, arguments, count, NULL);
    Py_DECREF(method);
    return result;
}

/** Moves the schema and the array @c __arrow_c_device_array__, or @c __arrow_c_array__ for a host
 *  export, answers into @p column; 0, or -1 with an exception set. */
static int arrow_column_take_array(PyObject* object, int device, usearch_executor_t executor, arrow_column_t* column) {
    char const* const method = device ? "__arrow_c_device_array__" : "__arrow_c_array__";
    PyObject* const pair = method_call(object, method, NULL, NULL);
    if (!pair) return -1;
    struct ArrowSchema* schema = NULL;
    struct ArrowArray* array = NULL;
    if (PyTuple_Check(pair) && PyTuple_GET_SIZE(pair) == 2) {
        schema = (struct ArrowSchema*)PyCapsule_GetPointer(PyTuple_GET_ITEM(pair, 0), "arrow_schema");
        void* const pointer = schema ? PyCapsule_GetPointer(PyTuple_GET_ITEM(pair, 1),
                                                            device ? "arrow_device_array" : "arrow_array")
                                     : NULL;
        struct ArrowDeviceArray const* const device_array = device ? (struct ArrowDeviceArray const*)pointer : NULL;
        array = device_array ? (arrow_column_admit(device_array, executor, column) == 0
                                    ? &((struct ArrowDeviceArray*)pointer)->array
                                    : NULL)
                             : (struct ArrowArray*)pointer;
    }
    else PyErr_Format(PyExc_TypeError, "%s must answer a schema and an array capsule", method);
    column->chunks = array ? (struct ArrowArray*)PyMem_Malloc(sizeof(struct ArrowArray)) : NULL;
    if (array && !column->chunks) PyErr_NoMemory();
    if (column->chunks) {
        column->schema = *schema, schema->release = NULL;
        column->chunks[0] = *array, array->release = NULL;
        column->chunks_count = 1;
    }
    Py_DECREF(pair);
    return column->chunks ? 0 : -1;
}

/** Raises the failure @p code of @p stream's last call; always -1. */
static int arrow_stream_raise(struct ArrowArrayStream* stream, int code) {
    char const* const message = stream->get_last_error(stream);
    PyErr_Format(PyExc_ValueError, "the Arrow stream failed with code %d: %s", code, message ? message : "no message");
    return -1;
}

/** Raises the failure @p code of @p stream's last call; always -1. */
static int arrow_device_stream_raise(struct ArrowDeviceArrayStream* stream, int code) {
    char const* const message = stream->get_last_error(stream);
    PyErr_Format(PyExc_ValueError, "the Arrow stream failed with code %d: %s", code, message ? message : "no message");
    return -1;
}

/** Drains the stream @c __arrow_c_device_stream__ answers into @p column, admitting each chunk;
 *  0, or -1 with an exception set. */
static int arrow_column_take_device_stream(PyObject* object, usearch_executor_t executor, arrow_column_t* column) {
    PyObject* const capsule = method_call(object, "__arrow_c_device_stream__", NULL, NULL);
    if (!capsule) return -1;
    struct ArrowDeviceArrayStream* const stream = (struct ArrowDeviceArrayStream*)PyCapsule_GetPointer(
        capsule, "arrow_device_array_stream");
    int status = -1;
    if (stream) {
        int const code = stream->get_schema(stream, &column->schema);
        status = code ? arrow_device_stream_raise(stream, code) : 0;
    }
    for (size_t capacity = 0; status == 0;) {
        if (column->chunks_count == capacity) {
            capacity = capacity ? capacity * 2 : 4;
            struct ArrowArray* const grown = (struct ArrowArray*)PyMem_Realloc(column->chunks,
                                                                               capacity * sizeof(struct ArrowArray));
            if (!grown) {
                PyErr_NoMemory();
                status = -1;
                break;
            }
            column->chunks = grown;
        }
        struct ArrowDeviceArray next;
        memset(&next, 0, sizeof(next));
        int const code = stream->get_next(stream, &next);
        if (code) status = arrow_device_stream_raise(stream, code);
        else if (!next.array.release) break;
        else {
            column->chunks[column->chunks_count++] = next.array;
            status = arrow_column_admit(&next, executor, column);
        }
    }
    Py_DECREF(capsule);
    return status;
}

/** Drains the stream @c __arrow_c_stream__ answers into @p column; 0, or -1 with an exception
 *  set. */
static int arrow_column_take_stream(PyObject* object, arrow_column_t* column) {
    PyObject* const capsule = method_call(object, "__arrow_c_stream__", NULL, NULL);
    if (!capsule) return -1;
    struct ArrowArrayStream* const stream = (struct ArrowArrayStream*)PyCapsule_GetPointer(capsule,
                                                                                           "arrow_array_stream");
    int status = -1;
    if (stream) {
        int const code = stream->get_schema(stream, &column->schema);
        status = code ? arrow_stream_raise(stream, code) : 0;
    }
    for (size_t capacity = 0; status == 0;) {
        if (column->chunks_count == capacity) {
            capacity = capacity ? capacity * 2 : 4;
            struct ArrowArray* const grown = (struct ArrowArray*)PyMem_Realloc(column->chunks,
                                                                               capacity * sizeof(struct ArrowArray));
            if (!grown) {
                PyErr_NoMemory();
                status = -1;
                break;
            }
            column->chunks = grown;
        }
        struct ArrowArray* const next = &column->chunks[column->chunks_count];
        memset(next, 0, sizeof(*next));
        int const code = stream->get_next(stream, next);
        if (code) status = arrow_stream_raise(stream, code);
        else if (!next->release) break;
        else ++column->chunks_count;
    }
    Py_DECREF(capsule);
    return status;
}

/** A new capsule over the Arrow column @p object exports, a device array or stream before a host
 *  one, its producer followed by @p executor; NULL, raising nothing, when it exports none. */
static PyObject* arrow_column_from_object(PyObject* object, usearch_executor_t executor) {
    static char const* const protocols[4] = {"__arrow_c_device_array__", "__arrow_c_device_stream__",
                                             "__arrow_c_array__", "__arrow_c_stream__"};
    int protocol = 0;
    while (protocol != 4 && !PyObject_HasAttrString(object, protocols[protocol])) ++protocol;
    if (protocol == 4) return NULL;
    arrow_column_t* const column = (arrow_column_t*)PyMem_Calloc(1, sizeof(arrow_column_t));
    if (!column) return PyErr_NoMemory();
    column->device_type = ARROW_DEVICE_CPU;
    PyObject* const capsule = PyCapsule_New(column, arrow_column_name, arrow_column_free);
    if (!capsule) {
        PyMem_Free(column);
        return NULL;
    }
    int const taken = protocol == 0   ? arrow_column_take_array(object, 1, executor, column)
                      : protocol == 1 ? arrow_column_take_device_stream(object, executor, column)
                      : protocol == 2 ? arrow_column_take_array(object, 0, executor, column)
                                      : arrow_column_take_stream(object, column);
    if (taken == 0) return capsule;
    Py_DECREF(capsule);
    return NULL;
}

/** Raises a converter's refusal of an Arrow column; always -1. */
static int arrow_column_refuse(usearch_status_t status, char const* expected) {
    return usearch_py_raise(status, "expected an Arrow column of %s with no nulls", expected);
}

/** Reads the column of @p capsule as a matrix, taking the reference: one chunk stays in place, and
 *  several gather into one run of rows. */
static int matrix_from_arrow(PyObject* capsule, usearch_dtype_t dtype_hint, usearch_matrix_view_t* view,
                             usearch_py_buffer_backing_t* backing) {
    arrow_column_t* const column = (arrow_column_t*)PyCapsule_GetPointer(capsule, arrow_column_name);
    usearch_rows_view_t rows = {0};
    size_t total = 0;
    for (size_t chunk = 0; chunk != column->chunks_count; ++chunk) {
        size_t count = 0;
        usearch_status_t const status = usearch_rows_view_from_arrow(&column->schema, &column->chunks[chunk], &rows,
                                                                     &count);
        if (status != usearch_status_success_k) {
            Py_DECREF(capsule);
            return arrow_column_refuse(status, "fixed-size lists");
        }
        total += count;
    }
    if (!column->chunks_count) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_shape_mismatch_k, "the Arrow stream holds no chunk");
    }
    if (dtype_hint != usearch_dtype_unknown_k && dtype_hint != rows.dtype) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_unknown_kind_k, "the Arrow column holds %s, not the named %s",
                                usearch_dtype_name(rows.dtype), usearch_dtype_name(dtype_hint));
    }
    if (column->chunks_count > 1 && !arrow_host_readable(column->device_type)) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_device_k, "an Arrow device stream of several chunks cannot gather");
    }
    if (column->chunks_count > 1) {
        column->gathered = PyMem_Malloc(total ? total * rows.stride : 1);
        if (!column->gathered) {
            Py_DECREF(capsule);
            PyErr_NoMemory();
            return -1;
        }
        char* cursor = (char*)column->gathered;
        for (size_t chunk = 0; chunk != column->chunks_count; ++chunk) {
            usearch_rows_view_t held = {0};
            size_t count = 0;
            usearch_rows_view_from_arrow(&column->schema, &column->chunks[chunk], &held, &count);
            if (count) memcpy(cursor, held.data, count * held.stride);
            cursor += count * held.stride;
        }
        arrow_column_release_chunks(column);
        rows.data = column->gathered;
    }
    view->data = rows.data;
    view->rows = total;
    view->columns = rows.columns;
    view->stride = rows.stride;
    view->dtype = rows.dtype;
    memset(&backing->buffer, 0, sizeof(backing->buffer));
    backing->synthesized_owner = capsule;
    backing->device_memory = !arrow_host_readable(column->device_type);
    return 0;
}

#pragma endregion Arrow Inputs

#pragma region DLPack

/** A new tuple of @p first and @p second, as DLPack spells devices and versions; NULL with an
 *  exception set. */
static PyObject* integer_pair_to_tuple(long first, long second) {
    PyObject* const pair = PyTuple_New(2);
    PyObject* const left = pair ? PyLong_FromLong(first) : NULL;
    PyObject* const right = left ? PyLong_FromLong(second) : NULL;
    if (!right) {
        Py_XDECREF(left);
        Py_XDECREF(pair);
        return NULL;
    }
    PyTuple_SET_ITEM(pair, 0, left);
    PyTuple_SET_ITEM(pair, 1, right);
    return pair;
}

/** Reads the tuple of two integers @p object holds under @p field into @p first and @p second; 0,
 *  or -1 with an exception set. */
static int integer_pair_from_object(PyObject* object, char const* field, long* first, long* second) {
    if (!PyTuple_Check(object) || PyTuple_GET_SIZE(object) != 2)
        return PyErr_Format(PyExc_TypeError, "'%s' must be a tuple of two integers", field), -1;
    *first = PyLong_AsLong(PyTuple_GET_ITEM(object, 0));
    *second = PyLong_AsLong(PyTuple_GET_ITEM(object, 1));
    return PyErr_Occurred() ? -1 : 0;
}

/** The capsule a DLPack import holds for one call, releasing the producer's tensor once freed. */
static char const dlpack_import_name[] = "usearch.dlpack_import";

static void dlpack_import_free(PyObject* capsule) {
    void* const managed = PyCapsule_GetPointer(capsule, dlpack_import_name);
    // The context marks a versioned tensor, whose deleter sits at another offset.
    if (PyCapsule_GetContext(capsule)) {
        DLManagedTensorVersioned* const versioned = (DLManagedTensorVersioned*)managed;
        if (versioned->deleter) versioned->deleter(versioned);
    }
    else {
        DLManagedTensor* const legacy = (DLManagedTensor*)managed;
        if (legacy->deleter) legacy->deleter(legacy);
    }
}

/** The dtype a DLPack type names, or unknown for one this module has no kind for. */
static usearch_dtype_t dlpack_dtype(DLDataType type) {
    if (type.lanes != 1) return usearch_dtype_unknown_k;
    switch (type.code) {
    case kDLFloat:
        return type.bits == 64   ? usearch_dtype_f64_k
               : type.bits == 32 ? usearch_dtype_f32_k
               : type.bits == 16 ? usearch_dtype_f16_k
                                 : usearch_dtype_unknown_k;
    case kDLBfloat: return type.bits == 16 ? usearch_dtype_bf16_k : usearch_dtype_unknown_k;
    case kDLFloat8_e4m3fn: return type.bits == 8 ? usearch_dtype_e4m3_k : usearch_dtype_unknown_k;
    case kDLFloat8_e5m2: return type.bits == 8 ? usearch_dtype_e5m2_k : usearch_dtype_unknown_k;
    case kDLInt:
        return type.bits == 32 ? usearch_dtype_i32_k : type.bits == 8 ? usearch_dtype_i8_k : usearch_dtype_unknown_k;
    case kDLUInt: return type.bits == 8 ? usearch_dtype_u8_k : usearch_dtype_unknown_k;
    case kDLBool: return type.bits == 8 ? usearch_dtype_u1x8_k : usearch_dtype_unknown_k;
    default: return usearch_dtype_unknown_k;
    }
}

/** The DLPack @c stream a consumer running on @p executor passes: the native handle of its first
 *  stream, so a producer still writing is ordered before the call reads, or None without one. */
static PyObject* executor_stream_object(usearch_executor_t executor) {
    if (!executor) return Py_NewRef(Py_None);
    void* stream = NULL;
    usearch_outcome_t outcome = {0};
    usearch_executor_stream_t named = {.executor = executor, .position = 0, .outcome = &outcome, .stream = &stream};
    usearch_executor_stream(&named);
    if (outcome.status == usearch_status_unsupported_k || (outcome.status == usearch_status_success_k && !stream))
        return Py_NewRef(Py_None);
    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    return PyLong_FromVoidPtr(stream);
}

/**
 *  @brief Synthesizes a @c Py_buffer over the tensor @c __dlpack__ exports, wherever it lives,
 *      naming the executor's stream for a device producer and None for a host producer.
 *  @return 1 when the import produced a buffer, 0 when the object exports no DLPack tensor or
 *      refuses to, -1 with an exception set otherwise.
 */
static int buffer_via_dlpack(PyObject* object, usearch_executor_t executor, usearch_py_buffer_backing_t* backing) {
    if (PyCapsule_CheckExact(object) || !PyObject_HasAttrString(object, "__dlpack__") ||
        !PyObject_HasAttrString(object, "__dlpack_device__"))
        return 0;
    PyObject* const method = PyObject_GetAttrString(object, "__dlpack__");
    PyObject* const no_arguments = method ? PyTuple_New(0) : NULL;
    PyObject* keywords = no_arguments ? PyDict_New() : NULL;
    PyObject* stream = keywords ? executor_stream_object(executor) : NULL;
    if (stream && stream != Py_None) {
        PyObject* const device = PyObject_CallMethod(object, "__dlpack_device__", NULL);
        long kind, ordinal;
        if (!device || integer_pair_from_object(device, "__dlpack_device__", &kind, &ordinal) != 0) Py_CLEAR(stream);
        else if (kind == kDLCPU) Py_SETREF(stream, Py_NewRef(Py_None));
        Py_XDECREF(device);
    }
    if (keywords && !stream) Py_CLEAR(keywords);
    if (keywords &&
        (usearch_py_dict_steal_item(keywords, "stream", Py_NewRef(stream)) != 0 ||
         usearch_py_dict_steal_item(keywords, "max_version",
                                    integer_pair_to_tuple(DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION)) != 0))
        Py_CLEAR(keywords);
    PyObject* capsule = keywords ? PyObject_Call(method, no_arguments, keywords) : NULL;
    // A producer predating versioned capsules refuses `max_version` as an unknown keyword, while
    // PyArrow refuses a type DLPack can't spell with a TypeError naming no keyword
    PyObject* const refusal = !capsule && keywords && PyErr_ExceptionMatches(PyExc_TypeError)
                                  ? PyErr_GetRaisedException()
                                  : NULL;
    PyObject* const refusal_text = refusal ? PyObject_Repr(refusal) : NULL;
    char const* const refusal_utf8 = refusal_text ? PyUnicode_AsUTF8(refusal_text) : NULL;
    int const keyword_refused = refusal_utf8 && strstr(refusal_utf8, "max_version");
    Py_XDECREF(refusal_text);
    if (refusal) PyErr_Clear();
    if (keyword_refused) {
        Py_DECREF(refusal);
        if (PyDict_DelItemString(keywords, "max_version") == 0) capsule = PyObject_Call(method, no_arguments, keywords);
    }
    else if (refusal) PyErr_SetRaisedException(refusal);
    Py_XDECREF(stream);
    Py_XDECREF(keywords);
    Py_XDECREF(no_arguments);
    Py_XDECREF(method);
    // A producer refusing with a TypeError, BufferError or ValueError leaves the next route to try.
    if (!capsule) return buffer_refusal_cleared() ? 0 : -1;

    int const versioned = PyCapsule_IsValid(capsule, "dltensor_versioned");
    if (!versioned && !PyCapsule_IsValid(capsule, "dltensor")) {
        Py_DECREF(capsule);
        PyErr_SetString(PyExc_TypeError, "__dlpack__ must answer a 'dltensor' or 'dltensor_versioned' capsule");
        return -1;
    }
    void* const managed = PyCapsule_GetPointer(capsule, versioned ? "dltensor_versioned" : "dltensor");
    DLTensor const* const tensor = versioned ? &((DLManagedTensorVersioned*)managed)->dl_tensor
                                             : &((DLManagedTensor*)managed)->dl_tensor;
    uint64_t const flags = versioned ? ((DLManagedTensorVersioned*)managed)->flags : 0;
    if (versioned && ((DLManagedTensorVersioned*)managed)->version.major != DLPACK_MAJOR_VERSION) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_unsupported_layout_k, "DLPack %u tensors are not supported",
                                (unsigned)((DLManagedTensorVersioned*)managed)->version.major);
    }
    DLDeviceType const device = tensor->device.device_type;
    if (device == kDLMetal) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_unsupported_k, "Metal exchange through DLPack is not supported yet");
    }
    if (device != kDLCPU && device != kDLCUDA && device != kDLCUDAManaged && device != kDLCUDAHost &&
        device != kDLROCM && device != kDLROCMHost) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_device_k, "DLPack device type %d is not memory USearch reads",
                                (int)device);
    }
    if (tensor->ndim < 1 || tensor->ndim > usearch_py_max_rank_k) {
        int const rank = (int)tensor->ndim;
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_shape_mismatch_k, "expected a vector or a matrix, got rank %d", rank);
    }
    if (tensor->dtype.lanes != 1 || tensor->dtype.bits % 8) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_unknown_kind_k, "DLPack scalars must be whole bytes in one lane");
    }

    // A NULL format for a type with no kind lets a named `dtype=` of the same width read it.
    usearch_dtype_t const kind = dlpack_dtype(tensor->dtype);
    Py_ssize_t const item_bytes = tensor->dtype.bits / 8;
    for (int axis = 0; axis != tensor->ndim; ++axis) {
        if (tensor->shape[axis] < 0) {
            Py_DECREF(capsule);
            return usearch_py_raise(usearch_status_shape_mismatch_k, "DLPack extents must not be negative");
        }
        backing->shape[axis] = (Py_ssize_t)tensor->shape[axis];
    }
    Py_ssize_t stride = item_bytes;
    for (int axis = tensor->ndim - 1; axis >= 0; --axis) {
        backing->strides[axis] = tensor->strides ? (Py_ssize_t)tensor->strides[axis] * item_bytes : stride;
        stride *= backing->shape[axis];
    }

    PyObject* const owner = PyCapsule_New(managed, dlpack_import_name, dlpack_import_free);
    if (!owner || (versioned && PyCapsule_SetContext(owner, managed) != 0) ||
        PyCapsule_SetName(capsule, versioned ? "used_dltensor_versioned" : "used_dltensor") != 0) {
        // Until the rename lands, the producer's capsule frees its tensor, so the owner must not.
        if (owner) PyCapsule_SetDestructor(owner, NULL);
        Py_XDECREF(owner);
        Py_DECREF(capsule);
        return -1;
    }
    Py_DECREF(capsule);

    Py_buffer* const buffer = &backing->buffer;
    memset(buffer, 0, sizeof(*buffer));
    buffer->buf = usearch_py_advance_bytes_(tensor->data, tensor->byte_offset);
    buffer->readonly = (flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0;
    buffer->itemsize = item_bytes;
    buffer->format = kind != usearch_dtype_unknown_k ? (char*)usearch_dtype_name(kind) : NULL;
    buffer->ndim = (int)tensor->ndim;
    buffer->len = stride;
    buffer->shape = backing->shape;
    buffer->strides = backing->strides;
    buffer->obj = NULL;
    backing->synthesized_owner = owner;
    backing->device_memory = !arrow_host_readable((ArrowDeviceType)device);
    return 1;
}

#pragma endregion DLPack

/**
 *  @brief Views the CUDA Array Interface of @p object in place, version 3 and unmasked, its
 *      producer's stream followed by @p executor and waited for from the host.
 *  @return 1 when it does, 0 when @p object answers none, or -1 with an exception set.
 */
static int buffer_via_cuda_array_interface(PyObject* object, usearch_executor_t executor,
                                           usearch_py_buffer_backing_t* backing) {
    PyObject* const described = PyObject_GetAttrString(object, "__cuda_array_interface__");
    if (!described) {
        if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return -1;
        PyErr_Clear();
        return 0;
    }
    PyObject* const data = PyDict_Check(described) ? PyDict_GetItemString(described, "data") : NULL;
    PyObject* const shape = PyDict_Check(described) ? PyDict_GetItemString(described, "shape") : NULL;
    PyObject* const typestr = PyDict_Check(described) ? PyDict_GetItemString(described, "typestr") : NULL;
    PyObject* const strides = PyDict_Check(described) ? PyDict_GetItemString(described, "strides") : NULL;
    PyObject* const mask = PyDict_Check(described) ? PyDict_GetItemString(described, "mask") : NULL;
    PyObject* const stream = PyDict_Check(described) ? PyDict_GetItemString(described, "stream") : NULL;
    int failed = 0;
    if (!data || !PyTuple_Check(data) || PyTuple_GET_SIZE(data) < 1 || !shape || !PyTuple_Check(shape) || !typestr ||
        !PyUnicode_Check(typestr))
        failed = (PyErr_SetString(PyExc_TypeError, "__cuda_array_interface__ must hold data, shape and typestr"), -1);
    else if (mask && mask != Py_None)
        failed = usearch_py_raise(usearch_status_unsupported_layout_k, "a masked CUDA array is not supported");
    else if (PyTuple_GET_SIZE(shape) < 1 || PyTuple_GET_SIZE(shape) > usearch_py_max_rank_k)
        failed = usearch_py_raise(usearch_status_shape_mismatch_k, "expected a vector or a matrix, got rank %zd",
                                  PyTuple_GET_SIZE(shape));
    Py_ssize_t const rank = failed ? 0 : PyTuple_GET_SIZE(shape);
    Py_ssize_t typestr_length = 0;
    char const* const spelled = failed ? NULL : PyUnicode_AsUTF8AndSize(typestr, &typestr_length);
    if (!failed && !spelled) failed = -1;
    dtype_naming_t const* const naming = failed ? NULL
                                                : dtype_naming(usearch_py_dtype_from_spelling(spelled, typestr_length));
    if (!failed && !naming)
        failed = usearch_py_raise(usearch_status_unknown_kind_k, "__cuda_array_interface__ names no dtype");
    Py_ssize_t const item_bytes = naming ? (Py_ssize_t)naming->unit_bytes : 0;
    for (Py_ssize_t axis = 0; !failed && axis != rank; ++axis) {
        backing->shape[axis] = PyLong_AsSsize_t(PyTuple_GET_ITEM(shape, axis));
        if (backing->shape[axis] < 0)
            failed = PyErr_Occurred()
                         ? -1
                         : usearch_py_raise(usearch_status_shape_mismatch_k, "CUDA extents must not be negative");
    }
    int const strided = !failed && strides && strides != Py_None;
    if (strided && (!PyTuple_Check(strides) || PyTuple_GET_SIZE(strides) != rank))
        failed = (PyErr_SetString(PyExc_TypeError, "__cuda_array_interface__ strides must match its shape"), -1);
    Py_ssize_t extent = item_bytes;
    for (Py_ssize_t axis = rank - 1; !failed && axis >= 0; --axis) {
        backing->strides[axis] = strided ? PyLong_AsSsize_t(PyTuple_GET_ITEM(strides, axis)) : extent;
        if (backing->strides[axis] == -1 && PyErr_Occurred()) failed = -1;
        extent *= backing->shape[axis];
    }
    void* const address = failed ? NULL : PyLong_AsVoidPtr(PyTuple_GET_ITEM(data, 0));
    if (!failed && !address && PyErr_Occurred()) failed = -1;
    // The interface names a producer's stream as an integer: a handle, or 1 and 2 for the defaults
    if (!failed && stream && stream != Py_None) {
        void* const producer = PyLong_Check(stream) && !PyBool_Check(stream) ? PyLong_AsVoidPtr(stream) : NULL;
        if (!producer)
            failed = PyErr_Occurred()
                         ? -1
                         : (PyErr_SetString(PyExc_TypeError, "a CUDA Array Interface stream is a nonzero integer"), -1);
        else failed = usearch_py_executor_follow_and_drain(executor, NULL, producer);
    }
    Py_DECREF(described);
    if (failed) return -1;
    Py_buffer* const buffer = &backing->buffer;
    memset(buffer, 0, sizeof(*buffer));
    buffer->buf = address;
    buffer->readonly = 1;
    buffer->itemsize = item_bytes;
    buffer->format = (char*)(naming->buffer_typestr ? naming->buffer_typestr : naming->numpy_typestr);
    buffer->ndim = (int)rank;
    buffer->len = extent;
    buffer->shape = backing->shape;
    buffer->strides = backing->strides;
    buffer->obj = NULL;
    backing->synthesized_owner = Py_NewRef(object);
    // The interface does not tell managed memory apart, which producers also name through DLPack
    backing->device_memory = 1;
    return 1;
}

int usearch_py_refuse_device_memory(usearch_py_buffer_backing_t* backing) {
    if (!backing->device_memory) return 0;
    usearch_py_buffer_release(backing);
    return usearch_py_raise(usearch_status_device_k, "the host reads this array, which lies in device memory");
}

int usearch_py_matrix_from_object(PyObject* object, usearch_executor_t executor, usearch_dtype_t dtype_hint,
                                  usearch_matrix_view_t* view, usearch_py_buffer_backing_t* backing) {
    backing->device_memory = 0;
    // DLPack, Arrow device then host, the CUDA Array Interface, then the buffer protocol
    int imported = buffer_via_dlpack(object, executor, backing);
    if (imported < 0) return -1;
    if (!imported) {
        PyObject* const column = arrow_column_from_object(object, executor);
        if (column) return matrix_from_arrow(column, dtype_hint, view, backing);
        if (PyErr_Occurred()) return -1;
        imported = buffer_via_cuda_array_interface(object, executor, backing);
        if (imported < 0) return -1;
    }
    if (!imported && buffer_from_object(object, backing) != 0) return -1;
    Py_buffer const* const buffer = &backing->buffer;

    if (buffer->ndim < 1 || buffer->ndim > usearch_py_max_rank_k) {
        int const rank = buffer->ndim;
        usearch_py_buffer_release(backing);
        return usearch_py_raise(usearch_status_shape_mismatch_k, "expected a vector or a matrix, got rank %d", rank);
    }

    usearch_dtype_t kind = dtype_hint;
    if (kind == usearch_dtype_unknown_k && buffer->format)
        kind = usearch_py_dtype_from_spelling(buffer->format, (Py_ssize_t)strlen(buffer->format));
    // Items naming no kind cross as one value each, for the library to refuse as an unknown kind.
    dtype_naming_t const* const naming = dtype_naming(kind);
    size_t const values_packed = naming ? naming->values_packed : 1;
    // A named kind reinterprets the bytes, so it must be exactly as wide as the items the buffer
    // holds; anything else would read a float32 row as twice as many halves.
    if (naming && dtype_hint != usearch_dtype_unknown_k && buffer->itemsize != (Py_ssize_t)naming->unit_bytes) {
        Py_ssize_t const itemsize = buffer->itemsize;
        usearch_py_buffer_release(backing);
        return usearch_py_raise(usearch_status_unknown_kind_k,
                                "the buffer's items are %zd bytes wide, but the named kind stores %d", itemsize,
                                (int)naming->unit_bytes);
    }

    // Only the row stride may vary: a strided column would force a gather the kernels have
    // no form for, and the C surface has no argument to describe one.
    int const last_axis = buffer->ndim - 1;
    if (buffer->strides && buffer->strides[last_axis] != buffer->itemsize) {
        usearch_py_buffer_release(backing);
        return usearch_py_raise(usearch_status_unsupported_layout_k,
                                "expected a matrix whose rows are contiguous; only the row stride may vary");
    }

    // A shape counts storage units and the descriptor counts logical dimensions, so a sub-byte
    // kind widens by its packing factor - an eight-byte `u1x8` row is sixty-four dimensions.
    view->data = buffer->buf;
    view->dtype = kind;
    if (buffer->ndim == 1) {
        view->rows = 1;
        view->columns = (size_t)buffer->shape[0] * values_packed;
        view->stride = (size_t)buffer->len;
    }
    else {
        view->rows = (size_t)buffer->shape[0];
        view->columns = (size_t)buffer->shape[1] * values_packed;
        Py_ssize_t const stride_bytes = buffer->strides ? buffer->strides[0] : buffer->shape[1] * buffer->itemsize;
        if (stride_bytes < 0) {
            usearch_py_buffer_release(backing);
            return usearch_py_raise(usearch_status_unsupported_layout_k, "matrix rows must ascend in memory");
        }
        view->stride = (size_t)stride_bytes;
    }
    return 0;
}

#pragma endregion Buffer Acquisition

#pragma region Keys

static char const doc_Key[] =                                                                 //
    "Key(value=0)\n"                                                                          //
    "\n"                                                                                      //
    "A 128-bit entry identity, rendered as a lowercase dashed UUID.\n"                        //
    "Keys need not be unique: several entries may share one, and `count` reports how\n"       //
    "many. Integer identities sit in the low eight bytes. A key equals and hashes as\n"       //
    "the integer or `uuid.UUID` it reads as, and pickles as its sixteen bytes.\n"             //
    "\n"                                                                                      //
    "Args:\n"                                                                                 //
    "  value (int | str | bytes | uuid.UUID | Key, optional): The identity. Defaults to 0.\n" //
    "\n"                                                                                      //
    "Example:\n"                                                                              //
    "  >>> str(usearch.Key(42))\n"                                                            //
    "  '00000000-0000-0000-0000-00000000002a'\n"                                              //
    "  >>> int(usearch.Key('00000000-0000-0000-0000-00000000002a'))\n"                        //
    "  42";

static int key_from_text(char const* text, Py_ssize_t length, usearch_key_t* key) {
    unsigned char digits[32];
    Py_ssize_t written = 0;
    for (Py_ssize_t position = 0; position != length; ++position) {
        char const character = text[position];
        if (character == '-') continue;
        if (written == 32) return -1;
        unsigned char digit;
        if (character >= '0' && character <= '9') { digit = (unsigned char)(character - '0'); }
        else if (character >= 'a' && character <= 'f') { digit = (unsigned char)(character - 'a' + 10); }
        else if (character >= 'A' && character <= 'F') { digit = (unsigned char)(character - 'A' + 10); }
        else { return -1; }
        digits[written++] = digit;
    }
    if (written != 32) return -1;
    for (size_t byte_index = 0; byte_index != 16; ++byte_index)
        key->bytes[byte_index] = (uint8_t)((digits[byte_index * 2] << 4) | digits[byte_index * 2 + 1]);
    return 0;
}

int usearch_py_key_from_object(PyObject* object, usearch_key_t* key) {
    if (PyObject_TypeCheck(object, &KeyType)) {
        *key = ((Key*)object)->key;
        return 0;
    }
    // Sixteen raw bytes - a `bytes` literal, a `memoryview`, or one row of an identity
    // matrix - are the wire form already. Checked before the integer path, since an array
    // row exports both protocols and only this reading of it is meaningful.
    if (PyObject_CheckBuffer(object)) {
        Py_buffer buffer;
        if (PyObject_GetBuffer(object, &buffer, PyBUF_SIMPLE) == 0) {
            int const is_identity = buffer.len == 16 && buffer.itemsize == 1;
            if (is_identity) memcpy(key->bytes, buffer.buf, 16);
            PyBuffer_Release(&buffer);
            if (is_identity) return 0;
        }
        else if (!buffer_refusal_cleared()) { return -1; }
    }
    // `PyIndex_Check` rather than `PyLong_Check`, so a NumPy scalar - which is not a Python
    // integer but knows how to become one - is read the same way a literal is.
    if (PyIndex_Check(object)) {
        PyObject* const integer = PyNumber_Index(object);
        PyObject* const length = integer ? PyLong_FromLong(16) : NULL;
        PyObject* const order = length ? PyUnicode_FromString("big") : NULL;
        // Big-endian and unsigned, so integer identities sit in the low eight bytes and sort
        // the way the dashed rendering reads. `int.to_bytes` raises on negatives and overflow
        // for us, and this is never the batch path - those arrive as buffers.
        PyObject* const raw = order ? method_call(integer, "to_bytes", length, order) : NULL;
        Py_XDECREF(order);
        Py_XDECREF(length);
        Py_XDECREF(integer);
        if (!raw) return -1;
        memcpy(key->bytes, PyBytes_AS_STRING(raw), 16);
        Py_DECREF(raw);
        return 0;
    }
    if (PyUnicode_Check(object)) {
        Py_ssize_t length = 0;
        char const* const text = PyUnicode_AsUTF8AndSize(object, &length);
        if (!text) return -1;
        if (key_from_text(text, length, key) != 0)
            return usearch_py_raise(usearch_status_malformed_k, "the key is not thirty-two hexadecimal digits");
        return 0;
    }
    // `uuid.UUID` and anything else shaped like it, without importing the module.
    PyObject* const raw_bytes = PyObject_GetAttrString(object, "bytes");
    if (raw_bytes) {
        int const outcome = usearch_py_key_from_object(raw_bytes, key);
        Py_DECREF(raw_bytes);
        return outcome;
    }
    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return -1;
    PyErr_Clear();
    PyErr_Format(PyExc_TypeError, "cannot read a key from %S", Py_TYPE(object));
    return -1;
}

PyObject* usearch_py_key_to_object(usearch_key_t key) {
    Key* const instance = PyObject_New(Key, &KeyType);
    if (!instance) return NULL;
    instance->key = key;
    return (PyObject*)instance;
}

static PyObject* Key_tp_new(PyTypeObject* type, PyObject* args, PyObject* keywords) {
    Py_ssize_t const positional_args_count = PyTuple_GET_SIZE(args);
    if (positional_args_count > 1 || (keywords && PyDict_GET_SIZE(keywords) != 0)) {
        PyErr_SetString(PyExc_TypeError, "Key() takes one positional argument");
        return NULL;
    }
    PyObject* const value = positional_args_count == 1 ? PyTuple_GET_ITEM(args, 0) : NULL;

    Key* const instance = (Key*)type->tp_alloc(type, 0);
    if (!instance) return NULL;
    memset(instance->key.bytes, 0, sizeof(instance->key.bytes));
    if (value && usearch_py_key_from_object(value, &instance->key) != 0) {
        Py_DECREF(instance);
        return NULL;
    }
    return (PyObject*)instance;
}

static void Key_dealloc(Key* self) { Py_TYPE(self)->tp_free((PyObject*)self); }

static PyObject* Key_str(Key* self) {
    char rendered[36];
    size_t written = 0;
    for (size_t byte_index = 0; byte_index != 16; ++byte_index) {
        if (byte_index == 4 || byte_index == 6 || byte_index == 8 || byte_index == 10) rendered[written++] = '-';
        static char const digits[] = "0123456789abcdef";
        rendered[written++] = digits[self->key.bytes[byte_index] >> 4];
        rendered[written++] = digits[self->key.bytes[byte_index] & 0x0F];
    }
    return PyUnicode_FromStringAndSize(rendered, (Py_ssize_t)written);
}

static PyObject* Key_repr(Key* self) {
    PyObject* const rendered = Key_str(self);
    if (!rendered) return NULL;
    PyObject* const wrapped = PyUnicode_FromFormat("Key('%U')", rendered);
    Py_DECREF(rendered);
    return wrapped;
}

static PyObject* Key_int(Key* self) {
    PyObject* const raw = PyBytes_FromStringAndSize((char const*)self->key.bytes, 16);
    PyObject* const order = raw ? PyUnicode_FromString("big") : NULL;
    PyObject* const value = order ? method_call((PyObject*)&PyLong_Type, "from_bytes", raw, order) : NULL;
    Py_XDECREF(order);
    Py_XDECREF(raw);
    return value;
}

/**
 *  @brief Hashes as the integer this key compares equal to.
 *
 *  `Key(256) == 256` is true, so the two must hash alike or a dict keyed by one cannot be
 *  read by the other; a `uuid.UUID` hashes as its integer too, so it agrees for free.
 */
static Py_hash_t Key_hash(Key* self) {
    PyObject* const integer = Key_int(self);
    if (!integer) return -1;
    Py_hash_t const hashed = PyObject_Hash(integer);
    Py_DECREF(integer);
    return hashed;
}

/** Whether @p object hashes as the identity it reads as - a @c Key, an @c int or a @c uuid.UUID - rather than merely
 *  parsing into one, as text and bytes do while hashing as themselves. */
static int key_comparable(PyObject* object) {
    return PyObject_TypeCheck(object, &KeyType) || PyLong_Check(object) || PyObject_HasAttrString(object, "int");
}

static PyObject* Key_richcompare(PyObject* first, PyObject* second, int operation) {
    if (!key_comparable(first) || !key_comparable(second)) Py_RETURN_NOTIMPLEMENTED;
    usearch_key_t left, right;
    if (usearch_py_key_from_object(first, &left) != 0 || usearch_py_key_from_object(second, &right) != 0) {
        // An integer no key can hold is merely unequal; a `MemoryError` raised while reading one must not be
        // laundered into a silent `False`.
        if (!PyErr_ExceptionMatches(PyExc_TypeError) && !PyErr_ExceptionMatches(PyExc_OverflowError) &&
            !PyErr_ExceptionMatches(ErrorType))
            return NULL;
        PyErr_Clear();
        Py_RETURN_NOTIMPLEMENTED;
    }
    int const ordering = memcmp(left.bytes, right.bytes, 16);
    Py_RETURN_RICHCOMPARE(ordering, 0, operation);
}

/** Pickles as the type and its sixteen bytes, which `Key()` reads back. */
static PyObject* Key_reduce(PyObject* self, PyObject* unused) {
    PyObject* const raw = PyBytes_FromStringAndSize((char const*)((Key*)self)->key.bytes, 16);
    PyObject* const arguments = raw ? PyTuple_Pack(1, raw) : NULL;
    PyObject* const reduced = arguments ? PyTuple_Pack(2, (PyObject*)Py_TYPE(self), arguments) : NULL;
    Py_XDECREF(arguments);
    Py_XDECREF(raw);
    return reduced;
}

static PyObject* Key_get_bytes(Key* self, void* closure) {
    return PyBytes_FromStringAndSize((char const*)self->key.bytes, 16);
}

static char const doc_Key_bytes[] = "The sixteen identity bytes, most significant first.";

static PyGetSetDef Key_getset[] = {
    {"bytes", (getter)Key_get_bytes, NULL, doc_Key_bytes, NULL}, //
    {NULL, NULL, NULL, NULL, NULL},
};

static PyMethodDef Key_methods[] = {
    {"__reduce__", (PyCFunction)Key_reduce, METH_NOARGS, NULL}, //
    {NULL, NULL, 0, NULL},
};

static PyNumberMethods Key_as_number = {.nb_int = (unaryfunc)Key_int};

PyTypeObject KeyType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.Key",
    .tp_doc = doc_Key,
    .tp_basicsize = sizeof(Key),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = Key_tp_new,
    .tp_dealloc = (destructor)Key_dealloc,
    .tp_str = (reprfunc)Key_str,
    .tp_repr = (reprfunc)Key_repr,
    .tp_hash = (hashfunc)Key_hash,
    .tp_richcompare = Key_richcompare,
    .tp_as_number = &Key_as_number,
    .tp_methods = Key_methods,
    .tp_getset = Key_getset,
};

#pragma endregion Keys

#pragma region Key Batches

void usearch_py_keys_release(usearch_py_keys_t* batch) {
    PyMem_Free(batch->owned);
    usearch_py_buffer_release(&batch->backing);
    memset(batch, 0, sizeof(*batch));
}

/** Whether @p buffer is a vector of native integers, which @c keys_from_integers gathers without a
 *  Python call. */
static int keys_are_integers(Py_buffer const* buffer) {
    char const* format = buffer->format ? buffer->format : "B";
    if (*format == '@' || *format == '=') ++format;
    int const width = buffer->itemsize == 1 || buffer->itemsize == 2 || buffer->itemsize == 4 || buffer->itemsize == 8;
    return buffer->ndim == 1 && width && format[0] && !format[1] && strchr("bBhHiIlLqQnN", format[0]);
}

/** Gathers the integers of @p buffer into @p keys as @c usearch_py_key_from_object reads each; 0,
 *  or -1 with an @c OverflowError on a negative one, as `int.to_bytes` raises. */
static int keys_from_integers(Py_buffer const* buffer, usearch_key_t* keys) {
    char const* const format = buffer->format ? buffer->format : "B";
    int const is_signed = strchr("bhilqn", format[strlen(format) - 1]) != NULL;
    Py_ssize_t const stride = buffer->strides ? buffer->strides[0] : buffer->itemsize;
    unsigned const sign_shift = (unsigned)buffer->itemsize * 8 - 1;
    for (Py_ssize_t position = 0; position != buffer->shape[0]; ++position) {
        char const* const item = (char const*)buffer->buf + position * stride;
        uint8_t narrow8;
        uint16_t narrow16;
        uint32_t narrow32;
        uint64_t value;
        switch (buffer->itemsize) {
        case 1:
            memcpy(&narrow8, item, 1);
            value = narrow8;
            break;
        case 2:
            memcpy(&narrow16, item, 2);
            value = narrow16;
            break;
        case 4:
            memcpy(&narrow32, item, 4);
            value = narrow32;
            break;
        default: memcpy(&value, item, 8); break;
        }
        if (is_signed && (value >> sign_shift) & 1) {
            PyErr_SetString(PyExc_OverflowError, "can't convert negative int to unsigned");
            return -1;
        }
        memset(keys[position].bytes, 0, 8);
        for (size_t byte_index = 0; byte_index != 8; ++byte_index)
            keys[position].bytes[15 - byte_index] = (uint8_t)(value >> (byte_index * 8));
    }
    return 0;
}

/** Gathers @p chunk of Arrow integers of the C Data @p format into @p keys; 0, or -1 with an
 *  exception set. */
static int keys_from_arrow_integers(struct ArrowArray const* chunk, char const* format, usearch_key_t* keys) {
    static char const arrow_formats[] = "cCsSiIlL", buffer_formats[] = "bBhHiIqQ";
    size_t const kind = (size_t)(strchr(arrow_formats, format[0]) - arrow_formats);
    if (chunk->null_count > 0 || (chunk->null_count < 0 && chunk->buffers[0]))
        return arrow_column_refuse(usearch_status_invalid_argument_k, "integers");
    char const spelled[2] = {buffer_formats[kind], 0};
    Py_ssize_t shape = (Py_ssize_t)chunk->length;
    Py_buffer buffer = {0};
    buffer.itemsize = (Py_ssize_t)(1u << (kind / 2));
    buffer.buf = usearch_py_advance_bytes_((void*)chunk->buffers[1], chunk->offset * buffer.itemsize);
    buffer.ndim = 1;
    buffer.shape = &shape;
    buffer.format = (char*)spelled;
    return keys_from_integers(&buffer, keys);
}

/** Reads the column of @p capsule as @p expected keys, taking the reference: one chunk of 16-byte
 *  keys stays in place, and integers or several chunks gather. */
static int keys_from_arrow(PyObject* capsule, size_t expected, usearch_py_keys_t* batch) {
    arrow_column_t* const column = (arrow_column_t*)PyCapsule_GetPointer(capsule, arrow_column_name);
    if (!arrow_host_readable(column->device_type)) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_device_k, "keys live where the host cannot read them");
    }
    char const* const format = column->schema.format ? column->schema.format : "";
    int const integers = format[0] && !format[1] && strchr("cCsSiIlL", format[0]);
    size_t total = 0;
    for (size_t chunk = 0; chunk != column->chunks_count; ++chunk) total += (size_t)column->chunks[chunk].length;
    if (total != expected) {
        Py_DECREF(capsule);
        return usearch_py_raise(usearch_status_shape_mismatch_k, "the key count does not match the vector row count");
    }
    if (!integers && column->chunks_count == 1) {
        usearch_keys_view_t keys = {0};
        size_t count = 0;
        usearch_status_t const status = usearch_keys_view_from_arrow(&column->schema, &column->chunks[0], &keys,
                                                                     &count);
        if (status != usearch_status_success_k) {
            Py_DECREF(capsule);
            return arrow_column_refuse(status, "16-byte keys or integers");
        }
        batch->keys = (usearch_key_t*)keys.data;
        batch->backing.synthesized_owner = capsule;
        return 0;
    }
    batch->owned = (usearch_key_t*)PyMem_Malloc(expected ? expected * sizeof(usearch_key_t) : 1);
    if (!batch->owned) {
        Py_DECREF(capsule);
        PyErr_NoMemory();
        return -1;
    }
    usearch_key_t* cursor = batch->owned;
    for (size_t chunk = 0; chunk != column->chunks_count; ++chunk) {
        struct ArrowArray const* const array = &column->chunks[chunk];
        usearch_keys_view_t keys = {0};
        size_t count = (size_t)array->length;
        int const failed = integers ? keys_from_arrow_integers(array, format, cursor) : 0;
        usearch_status_t const status = integers || failed
                                            ? usearch_status_success_k
                                            : usearch_keys_view_from_arrow(&column->schema, array, &keys, &count);
        if (failed || status != usearch_status_success_k) {
            Py_DECREF(capsule);
            usearch_py_keys_release(batch);
            return failed ? -1 : arrow_column_refuse(status, "16-byte keys or integers");
        }
        if (!integers && count) memcpy(cursor, keys.data, count * sizeof(usearch_key_t));
        cursor += count;
    }
    Py_DECREF(capsule);
    batch->keys = batch->owned;
    return 0;
}

int usearch_py_keys_from_object(PyObject* object, size_t expected, usearch_py_keys_t* batch) {
    memset(batch, 0, sizeof(*batch));

    if (!PyObject_CheckBuffer(object)) {
        PyObject* const column = arrow_column_from_object(object, NULL);
        if (column) return keys_from_arrow(column, expected, batch);
        if (PyErr_Occurred()) return -1;
    }

    // An identity matrix is viewed outright and an integer vector gathered in C; everything else
    // walks the sequence below.
    if (PyObject_CheckBuffer(object)) {
        if (PyObject_GetBuffer(object, &batch->backing.buffer, PyBUF_STRIDES | PyBUF_FORMAT) != 0) {
            if (!buffer_refusal_cleared()) return -1;
        }
        else {
            Py_buffer* const buffer = &batch->backing.buffer;
            int const is_identity = buffer->ndim == 2 && buffer->shape[1] == (Py_ssize_t)sizeof(usearch_key_t) &&
                                    buffer->itemsize == 1 && PyBuffer_IsContiguous(buffer, 'C');
            int const is_integer = !is_identity && keys_are_integers(buffer);
            if ((is_identity || is_integer) && (size_t)buffer->shape[0] != expected) {
                usearch_py_keys_release(batch);
                return usearch_py_raise(usearch_status_shape_mismatch_k,
                                        "the key count does not match the vector row count");
            }
            if (is_identity) {
                batch->keys = (usearch_key_t*)buffer->buf;
                return 0;
            }
            if (is_integer) {
                batch->owned = (usearch_key_t*)PyMem_Malloc(expected ? expected * sizeof(usearch_key_t) : 1);
                if (!batch->owned) PyErr_NoMemory();
                if (!batch->owned || keys_from_integers(buffer, batch->owned) != 0) {
                    usearch_py_keys_release(batch);
                    return -1;
                }
                usearch_py_buffer_release(&batch->backing);
                batch->keys = batch->owned;
                return 0;
            }
            usearch_py_keys_release(batch);
        }
    }

    PyObject* const sequence = PySequence_Fast(object, "expected a sequence of keys or a buffer of identities");
    if (!sequence) return -1;
    if ((size_t)PySequence_Fast_GET_SIZE(sequence) != expected) {
        Py_DECREF(sequence);
        return usearch_py_raise(usearch_status_shape_mismatch_k, "the key count does not match the vector row count");
    }

    batch->owned = (usearch_key_t*)PyMem_Malloc(expected ? expected * sizeof(usearch_key_t) : 1);
    if (!batch->owned) {
        Py_DECREF(sequence);
        PyErr_NoMemory();
        return -1;
    }
    for (size_t entry_index = 0; entry_index != expected; ++entry_index) {
        if (usearch_py_key_from_object(PySequence_Fast_GET_ITEM(sequence, entry_index), &batch->owned[entry_index]) !=
            0) {
            Py_DECREF(sequence);
            usearch_py_keys_release(batch);
            return -1;
        }
    }
    Py_DECREF(sequence);
    batch->keys = batch->owned;
    return 0;
}

#pragma endregion Key Batches

#pragma region Matches

static char const doc_Match[] =                                             //
    "Match(key, distance)\n"                                                //
    "\n"                                                                    //
    "One scored entry: the identity found and its distance, unpacking as\n" //
    "`key, distance = match`.\n"                                            //
    "\n"                                                                    //
    "Attributes:\n"                                                         //
    "  key (Key): The identity of the matched entry.\n"                     //
    "  distance (float): The distance to the query, in the index's own metric.";

static PyStructSequence_Field Match_fields[] = {
    {"key", "The identity of the matched entry."},
    {"distance", "The distance to the query, in the index's own metric."},
    {NULL, NULL},
};

PyStructSequence_Desc usearch_py_match_desc = {"usearch.Match", doc_Match, Match_fields, 2};

PyTypeObject MatchType;

PyObject* usearch_py_match_to_object(usearch_key_t key, usearch_distance_t distance) {
    PyObject* const match = PyStructSequence_New(&MatchType);
    PyObject* const key_object = match ? usearch_py_key_to_object(key) : NULL;
    PyObject* const distance_object = key_object ? PyFloat_FromDouble(distance) : NULL;
    if (!distance_object) {
        Py_XDECREF(key_object);
        Py_XDECREF(match);
        return NULL;
    }
    PyStructSequence_SET_ITEM(match, 0, key_object);
    PyStructSequence_SET_ITEM(match, 1, distance_object);
    return match;
}

PyObject* usearch_py_struct_sequence_steal(PyTypeObject* type, PyObject** fields, Py_ssize_t count) {
    PyObject* result = NULL;
    Py_ssize_t filled = 0;
    while (filled != count && fields[filled]) ++filled;
    if (filled == count) result = PyStructSequence_New(type);
    if (!result) {
        for (Py_ssize_t field = 0; field != count; ++field) Py_XDECREF(fields[field]);
        return NULL;
    }
    for (Py_ssize_t field = 0; field != count; ++field) PyStructSequence_SET_ITEM(result, field, fields[field]);
    return result;
}

static char const doc_DenseReachability[] = //
    "DenseReachability\n"                   //
    "\n"                                    //
    "One reachability audit, as `health` takes it and a `RefineReport` holds it twice.";

static PyGetSetDef DenseReachability_getset[] = {
    {"audited", usearch_py_size_getter, NULL, "Entries published when the audit started, the population it judged.",
     (void*)offsetof(DenseReachability, reachability.audited)},
    {"reachable", usearch_py_size_getter, NULL, "Of those, the entries a search reaches from the root.",
     (void*)offsetof(DenseReachability, reachability.reachable)},
    {"depth_from_root", usearch_py_size_getter, NULL, "Depths the sweep from the root took.",
     (void*)offsetof(DenseReachability, reachability.depth_from_root)},
    {"depth_to_root", usearch_py_size_getter, NULL, "Depths the sweep toward the root took.",
     (void*)offsetof(DenseReachability, reachability.depth_to_root)},
    {"unlinked", usearch_py_size_getter, NULL, "Entries no reached entry links to.",
     (void*)offsetof(DenseReachability, reachability.unlinked)},
    {"underlinked", usearch_py_size_getter, NULL, "Entries linked to by fewer entries than they link to.",
     (void*)offsetof(DenseReachability, reachability.underlinked)},
    {"beyond_most_populated_depth", usearch_py_size_getter, NULL,
     "Entries deeper than the depth holding the most entries.",
     (void*)offsetof(DenseReachability, reachability.beyond_most_populated_depth)},
    {"unreached_islands", usearch_py_size_getter, NULL, "Islands no entry outside them links into.",
     (void*)offsetof(DenseReachability, reachability.unreached_islands)},
    {"stranded_islands", usearch_py_size_getter, NULL, "Islands that link to no entry outside them.",
     (void*)offsetof(DenseReachability, reachability.stranded_islands)},
    {"components", usearch_py_size_getter, NULL, "Components when direction is ignored.",
     (void*)offsetof(DenseReachability, reachability.components)},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyObject* DenseReachability_repr(DenseReachability* self) {
    return PyUnicode_FromFormat("DenseReachability(audited=%zu, reachable=%zu)", self->reachability.audited,
                                self->reachability.reachable);
}

PyTypeObject DenseReachabilityType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.DenseReachability",
    .tp_doc = doc_DenseReachability,
    .tp_basicsize = sizeof(DenseReachability),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_repr = (reprfunc)DenseReachability_repr,
    .tp_getset = DenseReachability_getset,
};

PyObject* usearch_py_reachability_to_object(usearch_reachability_t const* reachability) {
    DenseReachability* const object = (DenseReachability*)DenseReachabilityType.tp_alloc(&DenseReachabilityType, 0);
    if (object) object->reachability = *reachability;
    return (PyObject*)object;
}

static char const doc_RefineReport[] = //
    "RefineReport\n"                   //
    "\n"                               //
    "What one `refine` or `reshard` did to the graph, or what a plan did once finished.";

static PyObject* RefineReport_get_verdict(RefineReport* self, void* closure) {
    return usearch_py_enum_to_object(&usearch_py_refine_verdict, (int)self->report.verdict);
}

static PyObject* RefineReport_get_opening(RefineReport* self, void* closure) {
    return usearch_py_reachability_to_object(&self->report.opening);
}

static PyObject* RefineReport_get_reachability(RefineReport* self, void* closure) {
    return usearch_py_reachability_to_object(&self->report.reachability);
}

static PyGetSetDef RefineReport_getset[] = {
    {"reselected", usearch_py_size_getter, NULL, "Entries the restitch selected neighbors for.",
     (void*)offsetof(RefineReport, report.reselected)},
    {"changed", usearch_py_size_getter, NULL, "Of those, the entries whose neighbor set changed.",
     (void*)offsetof(RefineReport, report.changed)},
    {"islands_found", usearch_py_size_getter, NULL, "Entries the first audit found not reached both ways.",
     (void*)offsetof(RefineReport, report.islands_found)},
    {"islands_reconnected", usearch_py_size_getter, NULL,
     "Links written between an island and an entry reached both ways.",
     (void*)offsetof(RefineReport, report.islands_reconnected)},
    {"neighborhoods", usearch_py_size_getter, NULL, "Neighborhoods the round re-stitched.",
     (void*)offsetof(RefineReport, report.neighborhoods)},
    {"widest_neighborhood", usearch_py_size_getter, NULL, "Entries of the widest neighborhood.",
     (void*)offsetof(RefineReport, report.widest_neighborhood)},
    {"added_links", usearch_py_size_getter, NULL, "Links the round added.",
     (void*)offsetof(RefineReport, report.added_links)},
    {"dropped_links", usearch_py_size_getter, NULL, "Links the round dropped.",
     (void*)offsetof(RefineReport, report.dropped_links)},
    {"verdict", (getter)RefineReport_get_verdict, NULL, "What the round concluded, as a `RefineVerdict`.", NULL},
    {"opening", (getter)RefineReport_get_opening, NULL, "The `DenseReachability` audit opening the round.", NULL},
    {"reachability", (getter)RefineReport_get_reachability, NULL,
     "The `DenseReachability` audit closing the heal, as `health` would take it right after.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyObject* RefineReport_repr(RefineReport* self) {
    return PyUnicode_FromFormat("RefineReport(verdict=%s, reselected=%zu, changed=%zu)",
                                usearch_refine_verdict_name(self->report.verdict), self->report.reselected,
                                self->report.changed);
}

PyTypeObject RefineReportType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.RefineReport",
    .tp_doc = doc_RefineReport,
    .tp_basicsize = sizeof(RefineReport),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_repr = (reprfunc)RefineReport_repr,
    .tp_getset = RefineReport_getset,
};

PyObject* usearch_py_refine_report_to_object(usearch_refine_report_t const* report) {
    RefineReport* const object = (RefineReport*)RefineReportType.tp_alloc(&RefineReportType, 0);
    if (object) object->report = *report;
    return (PyObject*)object;
}

#pragma endregion Matches

#pragma region Arguments

int usearch_py_arguments_parse(char const* verb, PyObject* const* args, Py_ssize_t positional_args_count,
                               PyObject* args_names_tuple, Py_ssize_t positional_only, Py_ssize_t positional_max,
                               usearch_py_argument_t const* arguments, size_t count) {
    if (positional_args_count > positional_max) {
        PyErr_Format(PyExc_TypeError, "%s() takes at most %zd positional arguments, received %zd", verb, positional_max,
                     positional_args_count);
        return -1;
    }
    for (size_t position = 0; position != count; ++position) *arguments[position].value = NULL;
    for (Py_ssize_t position = 0; position != positional_args_count; ++position)
        *arguments[position].value = args[position];

    Py_ssize_t const args_names_count = args_names_tuple ? PyTuple_GET_SIZE(args_names_tuple) : 0;
    for (Py_ssize_t name_index = 0; name_index != args_names_count; ++name_index) {
        PyObject* const name = PyTuple_GET_ITEM(args_names_tuple, name_index);
        size_t position = (size_t)positional_only;
        while (position != count && PyUnicode_CompareWithASCIIString(name, arguments[position].name) != 0) ++position;
        if (position == count) {
            PyErr_Format(PyExc_TypeError, "%s() got an unexpected keyword argument %R", verb, name);
            return -1;
        }
        if (*arguments[position].value) {
            PyErr_Format(PyExc_TypeError, "%s() got multiple values for argument '%s'", verb, arguments[position].name);
            return -1;
        }
        *arguments[position].value = args[positional_args_count + name_index];
    }
    for (Py_ssize_t position = 0; position != positional_only; ++position)
        if (!*arguments[position].value) {
            PyErr_Format(PyExc_TypeError, "%s() missing required argument '%s'", verb, arguments[position].name);
            return -1;
        }
    return 0;
}

/** Reads one 32-bit integer of the option @p field; 0, or -1 with an exception set. */
static int ordinal_from_item(PyObject* item, char const* field, int32_t* ordinal) {
    // `long` is 32 bits on Windows, so a wide ordinal would fail there as a non-integer.
    long long const value = PyLong_AsLongLong(item);
    if (value == -1 && PyErr_Occurred()) {
        usearch_py_raise_from_cause(PyExc_TypeError, "the '%s' option must hold integers", field);
        return -1;
    }
    if (value < INT32_MIN || value > INT32_MAX)
        return usearch_py_raise(usearch_status_invalid_argument_k,
                                "the '%s' option holds %lld, outside the 32-bit range", field, value);
    *ordinal = (int32_t)value;
    return 0;
}

/** Looks a GPU up by its vendor's @p name , without the GIL, as the first call loads drivers. */
static usearch_status_t position_from_name(char const* name, Py_ssize_t length, int32_t* position) {
    usearch_status_t status;
    Py_BEGIN_ALLOW_THREADS;
    status = usearch_device_from_name((usearch_bytes_view_t) {(uint8_t const*)name, (size_t)length}, position);
    Py_END_ALLOW_THREADS;
    return status;
}

/** Spells a listed @p device into @p name as its vendor's runtime does, like "cuda:0"; its length,
 *  or -1 with an exception set. */
static Py_ssize_t name_from_device(PyObject* device, char (*name)[32]) {
    long const vendor = PyLong_AsLong(PyStructSequence_GetItem(device, 0));
    long const vendor_ordinal = PyLong_AsLong(PyStructSequence_GetItem(device, 1));
    if (PyErr_Occurred()) return -1;
    char const* const runtime = vendor == usearch_gpu_vendor_nvidia_k  ? "cuda"
                                : vendor == usearch_gpu_vendor_amd_k   ? "rocm"
                                : vendor == usearch_gpu_vendor_apple_k ? "metal"
                                                                       : "unknown";
    return PyOS_snprintf(*name, sizeof(*name), "%s:%ld", runtime, vendor_ordinal);
}

/** Reads one GPU of the option @p field: its position, its name or its entry in @c gpu_devices ; 0,
 *  or -1 with an exception set. */
static int device_from_item(PyObject* item, char const* field, int32_t* position) {
    char listed[32];
    Py_ssize_t length = 0;
    char const* name = listed;
    if (Py_IS_TYPE(item, &GPUDeviceType)) length = name_from_device(item, &listed);
    else if (PyUnicode_Check(item)) name = PyUnicode_AsUTF8AndSize(item, &length);
    else if (PyIndex_Check(item)) return ordinal_from_item(item, field, position);
    else
        return PyErr_Format(PyExc_TypeError,
                            "the '%s' option takes positions, names & entries of `gpu_devices`, got %S", field,
                            Py_TYPE(item)),
               -1;
    if (!name || length < 0) return -1;
    usearch_status_t const status = position_from_name(name, length, position);
    if (status == usearch_status_success_k) return 0;
    return usearch_py_raise(status,
                            status == usearch_status_device_k
                                ? "the '%s' option names '%s', which this process cannot drive"
                                : "the '%s' option names '%s', expected 'cuda:N', 'rocm:N' or 'metal:N'",
                            field, name);
}

/** Reads every item of the sequence @p object through @p read, as the public readers document. */
static int ordinals_from_sequence(PyObject* object, char const* field,
                                  int (*read)(PyObject* item, char const* field, int32_t* ordinal), int32_t** ordinals,
                                  size_t* count) {
    *ordinals = NULL;
    *count = 0;
    if (!object || object == Py_None) return 0;

    // A tuple keeps its items while a lookup releases the GIL, which a caller's list may not.
    PyObject* const sequence = PySequence_Tuple(object);
    if (!sequence) {
        usearch_py_raise_from_cause(PyExc_TypeError, "the '%s' option must be a sequence", field);
        return -1;
    }
    Py_ssize_t const length = PyTuple_GET_SIZE(sequence);
    if (length == 0) {
        Py_DECREF(sequence);
        return 0;
    }

    int32_t* const claimed = (int32_t*)PyMem_Malloc((size_t)length * sizeof(int32_t));
    if (!claimed) {
        Py_DECREF(sequence);
        PyErr_NoMemory();
        return -1;
    }
    for (Py_ssize_t position = 0; position != length; ++position)
        if (read(PyTuple_GET_ITEM(sequence, position), field, &claimed[position]) != 0) {
            PyMem_Free(claimed);
            Py_DECREF(sequence);
            return -1;
        }
    Py_DECREF(sequence);
    *ordinals = claimed;
    *count = (size_t)length;
    return 0;
}

int usearch_py_ordinals_from_object(PyObject* object, char const* field, int32_t** ordinals, size_t* count) {
    return ordinals_from_sequence(object, field, ordinal_from_item, ordinals, count);
}

int usearch_py_devices_from_object(PyObject* object, int32_t** positions, size_t* count) {
    if (object && (PyUnicode_Check(object) || Py_IS_TYPE(object, &GPUDeviceType))) {
        PyErr_Format(PyExc_TypeError, "the 'devices' option takes a sequence of GPUs, got one %S", Py_TYPE(object));
        return -1;
    }
    return ordinals_from_sequence(object, "devices", device_from_item, positions, count);
}

int usearch_py_required_devices_from_object(char const* verb, PyObject* object, int32_t** positions, size_t* count) {
    if (object) return usearch_py_devices_from_object(object, positions, count);
    PyErr_Format(PyExc_TypeError, "%s() missing required argument 'devices'", verb);
    return -1;
}

int usearch_py_path_from_object(PyObject* object, usearch_bytes_view_t* path, PyObject** decoded) {
    PyObject* bytes_object = NULL;
    if (!PyUnicode_FSConverter(object, &bytes_object)) return -1;
    path->data = (uint8_t const*)PyBytes_AS_STRING(bytes_object);
    path->length = (size_t)PyBytes_GET_SIZE(bytes_object);
    *decoded = bytes_object;
    return 0;
}

/** The encoded objects trailing the views in the single block of @p paths. */
static PyObject** paths_encoded(usearch_py_paths_t const* paths) { return (PyObject**)(paths->views + paths->count); }

int usearch_py_paths_from_object(PyObject* object, usearch_py_paths_t* paths) {
    paths->views = NULL;
    paths->count = 0;
    if (!object || object == Py_None) return 0;

    PyObject* const sequence = PySequence_Fast(object, "expected a sequence of paths");
    if (!sequence) {
        usearch_py_raise_from_cause(PyExc_TypeError, "the 'paths' option must be a sequence of paths");
        return -1;
    }
    Py_ssize_t const length = PySequence_Fast_GET_SIZE(sequence);
    if (length == 0) {
        Py_DECREF(sequence);
        return 0;
    }

    // Both runs are pointer-aligned, so one block carves into views followed by their objects.
    size_t const block_bytes = (size_t)length * (sizeof(usearch_bytes_view_t) + sizeof(PyObject*));
    paths->views = (usearch_bytes_view_t*)PyMem_Malloc(block_bytes);
    if (!paths->views) {
        Py_DECREF(sequence);
        PyErr_NoMemory();
        return -1;
    }

    PyObject** const encoded = (PyObject**)(paths->views + length);
    for (Py_ssize_t position = 0; position != length; ++position) {
        if (usearch_py_path_from_object(PySequence_Fast_GET_ITEM(sequence, position), &paths->views[position],
                                        &encoded[position]) != 0) {
            while (position-- != 0) Py_DECREF(encoded[position]);
            PyMem_Free(paths->views);
            paths->views = NULL;
            Py_DECREF(sequence);
            return -1;
        }
    }
    Py_DECREF(sequence);
    paths->count = (size_t)length;
    return 0;
}

void usearch_py_paths_release(usearch_py_paths_t* paths) {
    if (!paths->views) return;
    PyObject** const encoded = paths_encoded(paths);
    for (size_t position = 0; position != paths->count; ++position) Py_XDECREF(encoded[position]);
    PyMem_Free(paths->views);
    paths->views = NULL;
    paths->count = 0;
}

int usearch_py_size_from_object(PyObject* object, char const* field, size_t* value) {
    if (!object) return 0;
    Py_ssize_t const signed_value = PyNumber_AsSsize_t(object, PyExc_OverflowError);
    if (signed_value == -1 && PyErr_Occurred()) return -1;
    if (signed_value < 0)
        return usearch_py_raise(usearch_status_invalid_argument_k, "the '%s' option must not be negative", field);
    *value = (size_t)signed_value;
    return 0;
}

int usearch_py_seed_from_object(PyObject* object, uint64_t* seed) {
    if (!object) return 0;
    unsigned long long const value = PyLong_AsUnsignedLongLong(object);
    if (value == (unsigned long long)-1 && PyErr_Occurred()) return -1;
    *seed = (uint64_t)value;
    return 0;
}

int usearch_py_class_from_object(PyObject* object, char const* field, usearch_py_enum_t const* classes, int* value) {
    *value = 0;
    if (!object || object == Py_None) return 0;
    return usearch_py_enum_from_object(object, field, classes, value);
}

PyObject* usearch_py_class_to_object(usearch_py_enum_t const* classes, int value) {
    return value ? usearch_py_enum_to_object(classes, value) : Py_NewRef(Py_None);
}

PyObject* usearch_py_size_getter(PyObject* self, void* closure) {
    size_t const* const field = usearch_py_advance_bytes_const_(self, (size_t)closure);
    return PyLong_FromSize_t(*field);
}

int usearch_py_checkpoint_from_object(PyObject* object, usearch_py_buffer_backing_t* backing) {
    memset(backing, 0, sizeof(*backing));
    if (PyObject_GetBuffer(object, &backing->buffer, PyBUF_C_CONTIGUOUS) != 0)
        return usearch_py_raise_from_cause(PyExc_ValueError, "the checkpoint buffer must be contiguous");
    return 0;
}

#pragma endregion Arguments

#pragma region Calls

/** The @c Deferred whose record is @p call. */
static Deferred* deferred_of(usearch_py_call_t* call) {
    return (Deferred*)(void*)((char*)call - offsetof(Deferred, call));
}

usearch_py_call_t* usearch_py_call_open(usearch_py_receiver_t const* receiver, usearch_py_call_t* stack) {
    usearch_py_call_t* call = stack;
    if (receiver->completion == usearch_completion_deferred_k) {
        Deferred* const deferred = PyObject_GC_New(Deferred, &DeferredType);
        if (!deferred) return NULL;
        deferred->origin = Py_NewRef(receiver->origin);
        atomic_init(&deferred->answering, 0);
        atomic_init(&deferred->answer, NULL);
        atomic_init(&deferred->raised, NULL);
        call = &deferred->call;
    }
    memset(call, 0, sizeof(*call));
    return call;
}

/** Holds the outputs of @p arena and checks they are still of @p generation; 0, or -1 with a
 *  @c ValueError set, the hold released again. */
static int arena_hold_outputs(PyObject* arena, uint64_t generation) {
    usearch_arena_t const handle = ((Arena*)arena)->handle;
    usearch_outcome_t outcome = {0};
    usearch_arena_hold_outputs(&(usearch_arena_hold_outputs_t) {.arena = handle, .outcome = &outcome});
    // A call holding the arena rewinds it unless refused, so an earlier result counts as gone
    if (outcome.status == usearch_status_contended_k)
        return PyErr_SetString(PyExc_ValueError, "the arena was reused by a later call"), -1;
    if (usearch_py_raise_on_outcome(&outcome) != 0) return -1;
    if (usearch_arena_generation(handle) == generation) return 0;
    usearch_arena_release_outputs(handle);
    PyErr_SetString(PyExc_ValueError, "the arena was reused by a later call");
    return -1;
}

/** Answers a final @p call: its failure, what its outputs convert into, or its result or None. */
static PyObject* call_answer(usearch_py_call_t* call) {
    if (usearch_py_raise_on_outcome(&call->outcome) != 0) return NULL;
    if (!call->arena) return call->answer ? call->answer(call) : Py_NewRef(call->result ? call->result : Py_None);
    // An answer read after a later call took the arena has nothing left to view
    if (arena_hold_outputs(call->arena, call->generation) != 0) return NULL;
    PyObject* const answer = call->answer ? call->answer(call) : Py_NewRef(call->result ? call->result : Py_None);
    usearch_arena_release_outputs(((Arena*)call->arena)->handle);
    return answer;
}

/** Lets go of everything @p call holds and passes, keeping whatever exception is set. */
static void call_release(usearch_py_call_t* call) {
    PyObject* const raised = PyErr_GetRaisedException();
    Py_CLEAR(call->arena);
    Py_CLEAR(call->result);
    usearch_py_holds_t* const holds = &call->holds;
    Py_CLEAR(holds->progress);
    Py_CLEAR(holds->stats);
    usearch_py_plan_t* const plan = (usearch_py_plan_t*)holds->plan;
    if (plan && plan->opener == call) plan->opener = NULL;
    Py_CLEAR(holds->plan);
    Py_CLEAR(holds->predicate);
    Py_CLEAR(holds->path);
    Py_CLEAR(holds->sources);
    Py_CLEAR(holds->targets);
    for (size_t slot = 0; slot != usearch_py_buffers_k; ++slot) usearch_py_buffer_release(&call->buffers[slot]);
    for (size_t slot = 0; slot != usearch_py_keys_k; ++slot) usearch_py_keys_release(&call->keys[slot]);
    usearch_py_paths_release(&call->paths);
    for (size_t slot = 0; slot != usearch_py_blocks_k; ++slot) {
        PyMem_Free(call->blocks[slot]);
        call->blocks[slot] = NULL;
    }
    PyErr_SetRaisedException(raised);
}

PyObject* usearch_py_call_finish(usearch_py_receiver_t const* receiver, usearch_py_call_t* call) {
    if (receiver->completion == usearch_completion_deferred_k) {
        Deferred* const deferred = deferred_of(call);
        PyObject_GC_Track(deferred);
        return (PyObject*)deferred;
    }
    PyObject* const answer = call_answer(call);
    call_release(call);
    return answer;
}

PyObject* usearch_py_call_discard(usearch_py_receiver_t const* receiver, usearch_py_call_t* call) {
    call_release(call);
    if (receiver->completion == usearch_completion_blocking_k) return NULL;
    Deferred* const deferred = deferred_of(call);
    atomic_store(&deferred->answering, 1);
    PyObject* const raised = PyErr_GetRaisedException();
    Py_DECREF(deferred);
    PyErr_SetRaisedException(raised);
    return NULL;
}

void* usearch_py_call_result(usearch_py_call_t* call, PyTypeObject* type) {
    call->result = type->tp_alloc(type, 0);
    return call->result;
}

#pragma endregion Calls

#pragma region Receivers and Deferred Calls

static char const doc_On[] =                                                                   //
    "On[Target]\n"                                                                             //
    "\n"                                                                                       //
    "An index bound to the executor its verbs block on, as `index.on(executor)` answers it,\n" //
    "or a cursor bound to the executor its pulls block on, as `cursor.on(executor)` does.\n"   //
    "\n"                                                                                       //
    "Offers the verbs of the index with the same arguments and answers; each call holds\n"     //
    "the executor while it runs, and one finding it held raises `ContendedError`. It\n"        //
    "holds the index and the executor, so it may outlive the names they were bound to.\n"      //
    "\n"                                                                                       //
    "Example:\n"                                                                               //
    "  >>> pool = usearch.Executor.for_ram(threads=2)\n"                                       //
    "  >>> usearch.DenseIndex.init_ram(4).on(pool).describe().size\n"                          //
    "  0";

static char const doc_DeferredOn[] =                                                          //
    "DeferredOn[Target]\n"                                                                    //
    "\n"                                                                                      //
    "An index bound to the executor its verbs submit to, as `index.deferred(executor)`\n"     //
    "answers it.\n"                                                                           //
    "\n"                                                                                      //
    "Offers the verbs of the index with the same arguments, each answering a `Deferred` at\n" //
    "once. Arguments the binding refuses raise at the call, while the engine's refusals,\n"   //
    "`ContendedError` from an executor another call holds included, raise at `await` or\n"    //
    "`wait()`. Its `progress` and `predicate` callbacks run on the pool's threads.\n"         //
    "`cursor` and `search_stream` answer iterators whose every step blocks, so it lacks them.";

int usearch_py_receiver_from_object(PyObject* self, usearch_py_receiver_t* receiver) {
    int const deferred = Py_IS_TYPE(self, &DeferredOnType);
    receiver->origin = self;
    receiver->index = self;
    receiver->executor = NULL;
    receiver->executor_object = NULL;
    receiver->completion = deferred ? usearch_completion_deferred_k : usearch_completion_blocking_k;
    if (!deferred && !Py_IS_TYPE(self, &OnType)) return 0;
    receiver->index = ((On*)self)->index;
    receiver->executor_object = ((On*)self)->executor;
    return usearch_py_executor_from_object((PyObject*)((On*)self)->executor, &receiver->executor);
}

int usearch_py_plan_hold(usearch_py_call_t* call, usearch_py_plan_t* plan) {
    if (plan->opener && usearch_outcome_status(&plan->opener->outcome) == usearch_status_deferred_k)
        return usearch_py_raise(usearch_status_contended_k, "another call is opening the plan");
    plan->opener = NULL;
    call->holds.plan = Py_NewRef((PyObject*)plan);
    return 0;
}

void usearch_py_plan_open(usearch_py_call_t* call, usearch_py_receiver_t const* receiver) {
    usearch_py_plan_t* const plan = (usearch_py_plan_t*)call->holds.plan;
    // The library marks only a deferred call, while a blocking one opens the plan without the GIL
    call->outcome.status = usearch_status_deferred_k;
    plan->opener = call;
    Py_XINCREF((PyObject*)receiver->executor_object);
    Py_XSETREF(plan->executor, receiver->executor_object);
}

PyObject* usearch_py_on_new(PyTypeObject* type, PyObject* index, PyObject* executor) {
    usearch_executor_t handle = NULL;
    if (usearch_py_executor_from_object(executor, &handle) != 0) return NULL;
    On* const on = PyObject_New(On, type);
    if (!on) return NULL;
    on->index = Py_NewRef(index);
    on->executor = (Executor*)Py_NewRef(executor);
    return (PyObject*)on;
}

static PyObject* On_tp_new(PyTypeObject* type, PyObject* args, PyObject* keywords) {
    PyErr_SetString(PyExc_TypeError, "receivers are built through index.on(executor) or index.deferred(executor)");
    return NULL;
}

static void On_dealloc(On* self) {
    Py_XDECREF((PyObject*)self->executor);
    Py_XDECREF(self->index);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static PyObject* On_repr(On* self) {
    return PyUnicode_FromFormat("%s(%R, %R)", Py_TYPE(self)->tp_name + sizeof("usearch.") - 1, self->index,
                                self->executor);
}

/** Every index or cursor type a receiver may hold, beside the verbs its receivers offer. */
static usearch_py_receiver_verbs_t const* const receiver_verbs[] = {
    &usearch_py_dense_receiver_verbs,      &usearch_py_dense_cursor_receiver_verbs,
    &usearch_py_sequence_receiver_verbs,   &usearch_py_sequence_cursor_receiver_verbs,
    &usearch_py_shapes_receiver_verbs,     &usearch_py_shapes_cursor_receiver_verbs,
    &usearch_py_geospatial_receiver_verbs, &usearch_py_geospatial_cursor_receiver_verbs,
};

/** Binds the verb @p name of the index the receiver holds, as its type's table names it; anything
 *  else resolves as on any object. */
static PyObject* On_getattro(PyObject* self, PyObject* name) {
    PyTypeObject* const index_type = Py_TYPE(((On*)self)->index);
    int const deferred = Py_IS_TYPE(self, &DeferredOnType);
    for (size_t row = 0; row != usearch_py_table_size_(receiver_verbs); ++row) {
        if (receiver_verbs[row]->index != index_type) continue;
        for (PyMethodDef* verb = deferred ? receiver_verbs[row]->deferred_on : receiver_verbs[row]->on; verb->ml_name;
             ++verb)
            if (PyUnicode_CompareWithASCIIString(name, verb->ml_name) == 0) return PyCFunction_New(verb, self);
    }
    return PyObject_GenericGetAttr(self, name);
}

static char const doc_receiver_class_getitem[] =                                                    //
    "Names the index or cursor the receiver addresses, as `On[DenseIndex]`, `On[DenseCursor]` or\n" //
    "`DeferredOn[ShapesIndex]`.";

static PyMethodDef On_methods[] = {
    {"__class_getitem__", Py_GenericAlias, METH_O | METH_CLASS, doc_receiver_class_getitem},
    {NULL, NULL, 0, NULL},
};

PyTypeObject OnType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.On",
    .tp_doc = doc_On,
    .tp_basicsize = sizeof(On),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = On_tp_new,
    .tp_dealloc = (destructor)On_dealloc,
    .tp_repr = (reprfunc)On_repr,
    .tp_getattro = On_getattro,
    .tp_methods = On_methods,
};

PyTypeObject DeferredOnType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.DeferredOn",
    .tp_doc = doc_DeferredOn,
    .tp_basicsize = sizeof(On),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = On_tp_new,
    .tp_dealloc = (destructor)On_dealloc,
    .tp_repr = (reprfunc)On_repr,
    .tp_getattro = On_getattro,
    .tp_methods = On_methods,
};

static char const doc_Deferred[] =                                                             //
    "Deferred[Answer]\n"                                                                       //
    "\n"                                                                                       //
    "A call a `DeferredOn` submitted, which answers once it is final.\n"                       //
    "\n"                                                                                       //
    "`await` suspends the coroutine until the call is final, and `wait()` blocks the thread\n" //
    "instead. Either answers what the blocking verb would have answered, or raises what it\n"  //
    "would have raised, as many times as it is asked; `status` polls without waiting. It\n"    //
    "holds the call and the buffers it reads until the call is final, so dropping it waits,\n" //
    "and passes its arena as the blocking verb would.\n"                                       //
    "\n"                                                                                       //
    "Example:\n"                                                                               //
    "  >>> import asyncio\n"                                                                   //
    "  >>> from array import array\n"                                                          //
    "  >>> pool = usearch.Executor.for_ram(threads=2)\n"                                       //
    "  >>> index = usearch.DenseIndex.init_ram(4)\n"                                           //
    "  >>> index.reserve(1)\n"                                                                 //
    "  >>> async def insert():\n"                                                              //
    "  ...     call = index.deferred(pool).insert([1], array('d', [0.1, 0.2, 0.3, 0.4]))\n"    //
    "  ...     return await call  # or: call.wait()\n"                                         //
    "  >>> asyncio.run(insert())\n"                                                            //
    "  >>> len(index)\n"                                                                       //
    "  1";

/** The status of the call @p deferred holds, as the library finishes it elsewhere. */
static usearch_status_t deferred_status(Deferred* deferred) { return usearch_outcome_status(&deferred->call.outcome); }

/** Blocks with the thread state detached until the call @p deferred holds is final. */
static void deferred_block(Deferred* deferred) {
    if (deferred_status(deferred) != usearch_status_deferred_k) return;
    Py_BEGIN_ALLOW_THREADS;
    usearch_outcome_wait(&deferred->call.outcome);
    Py_END_ALLOW_THREADS;
}

/**
 *  @brief Answers what a final @p self finished with.
 *
 *  The one thread taking the call answers it, lets go of its inputs and publishes; a thread asking
 *  while that one still answers is refused as contended rather than made to wait.
 */
static PyObject* deferred_answer(Deferred* self) {
    if (!atomic_exchange(&self->answering, 1)) {
        PyObject* const answer = call_answer(&self->call);
        PyObject* const raised = answer ? NULL : PyErr_GetRaisedException();
        call_release(&self->call);
        if (answer) atomic_store_explicit(&self->answer, answer, memory_order_release);
        else atomic_store_explicit(&self->raised, raised, memory_order_release);
    }
    PyObject* const raised = atomic_load_explicit(&self->raised, memory_order_acquire);
    if (raised) {
        PyErr_SetRaisedException(Py_NewRef(raised));
        return NULL;
    }
    PyObject* const answer = atomic_load_explicit(&self->answer, memory_order_acquire);
    if (answer) return Py_NewRef(answer);
    usearch_py_raise(usearch_status_contended_k, "another thread is answering this call");
    return NULL;
}

static char const doc_Deferred_status[] =                                                        //
    "The status of the call: `Status.DEFERRED` until it is final, then the final one, such as\n" //
    "`Status.SUCCESS`. Calls `usearch_outcome_status`.";

static PyObject* Deferred_get_status(Deferred* self, void* closure) {
    return usearch_py_enum_to_object(&usearch_py_status, (int)deferred_status(self));
}

static char const doc_Deferred_wait[] =                                                      //
    "wait() -> object\n"                                                                     //
    "\n"                                                                                     //
    "Blocks the calling thread, letting other threads run, until the call is final,\n"       //
    "then answers what the blocking verb would have answered; `await` is the native form.\n" //
    "Calls `usearch_outcome_wait`.\n"                                                        //
    "\n"                                                                                     //
    "Raises:\n"                                                                              //
    "  Error: What the blocking verb would have raised, `ContendedError` included when\n"    //
    "    another call held the executor or another thread is answering this one.";

static PyObject* Deferred_wait(Deferred* self, PyObject* unused) {
    deferred_block(self);
    return deferred_answer(self);
}

/** Answers the iterator of <tt>usearch._settled(self)</tt>, which re-polls the status once per turn
 *  of the running loop, so no thread is parked on the call. */
static PyObject* Deferred_await(PyObject* self) {
    PyObject* const package = PyImport_ImportModule("usearch");
    PyObject* const settled = package ? PyObject_GetAttrString(package, "_settled") : NULL;
    Py_XDECREF(package);
    PyObject* const coroutine = settled ? PyObject_CallOneArg(settled, self) : NULL;
    Py_XDECREF(settled);
    PyObject* const awaiting = coroutine ? method_call(coroutine, "__await__", NULL, NULL) : NULL;
    Py_XDECREF(coroutine);
    return awaiting;
}

static void Deferred_dealloc(Deferred* self) {
    PyObject_GC_UnTrack(self);
    // The library writes into the call this object holds, and reads the inputs it views, until the
    // call is final.
    if (!atomic_load(&self->answering)) {
        deferred_block(self);
        call_release(&self->call);
    }
    Py_XDECREF(atomic_load(&self->answer));
    Py_XDECREF(atomic_load(&self->raised));
    Py_XDECREF(self->origin);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

/** Visits what @p self holds; an unfinished call's own objects stay unvisited, so every cycle
 *  through them waits for a later collection rather than being cleared while the library still
 *  reads them. */
static int Deferred_traverse(Deferred* self, visitproc visit, void* arg) {
    PyObject* const answer = atomic_load_explicit(&self->answer, memory_order_relaxed);
    PyObject* const raised = atomic_load_explicit(&self->raised, memory_order_relaxed);
    Py_VISIT(self->origin);
    Py_VISIT(answer);
    Py_VISIT(raised);
    if (atomic_load(&self->answering) || deferred_status(self) == usearch_status_deferred_k) return 0;
    Py_VISIT(self->call.arena);
    Py_VISIT(self->call.result);
    usearch_py_holds_t const* const holds = &self->call.holds;
    Py_VISIT(holds->progress);
    Py_VISIT(holds->stats);
    Py_VISIT(holds->plan);
    Py_VISIT(holds->predicate);
    Py_VISIT(holds->path);
    Py_VISIT(holds->sources);
    Py_VISIT(holds->targets);
    return 0;
}

/** Breaks a garbage cycle through a final @p self; an unfinished one is left whole, as its
 *  traversal hid the cycle. */
static int Deferred_clear(Deferred* self) {
    if (deferred_status(self) == usearch_status_deferred_k) return 0;
    if (!atomic_exchange(&self->answering, 1)) call_release(&self->call);
    Py_XDECREF(atomic_exchange(&self->answer, NULL));
    Py_XDECREF(atomic_exchange(&self->raised, NULL));
    Py_CLEAR(self->origin);
    return 0;
}

static PyObject* Deferred_repr(Deferred* self) {
    return PyUnicode_FromFormat("Deferred(status=%s)", usearch_status_name(deferred_status(self)));
}

static PyMethodDef Deferred_methods[] = {
    {"wait", (PyCFunction)Deferred_wait, METH_NOARGS, doc_Deferred_wait},
    {"__class_getitem__", Py_GenericAlias, METH_O | METH_CLASS, "Names what `wait()` answers, as `Deferred[Matches]`."},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef Deferred_getset[] = {
    {"status", (getter)Deferred_get_status, NULL, doc_Deferred_status, NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyAsyncMethods Deferred_as_async = {.am_await = Deferred_await};

PyTypeObject DeferredType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.Deferred",
    .tp_doc = doc_Deferred,
    .tp_basicsize = sizeof(Deferred),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_new = NULL, // Answered by the verbs of a deferred receiver, never constructed by name.
    .tp_dealloc = (destructor)Deferred_dealloc,
    .tp_traverse = (traverseproc)Deferred_traverse,
    .tp_clear = (inquiry)Deferred_clear,
    .tp_repr = (reprfunc)Deferred_repr,
    .tp_as_async = &Deferred_as_async,
    .tp_methods = Deferred_methods,
    .tp_getset = Deferred_getset,
};

#pragma endregion Receivers and Deferred Calls

#pragma region Callbacks

int usearch_py_callable_from_object(PyObject* object, char const* field, PyObject** callable) {
    if (!object || object == Py_None) return 0;
    if (!PyCallable_Check(object)) {
        PyErr_Format(PyExc_TypeError, "the '%s' handler must be callable, got %S", field, Py_TYPE(object));
        return -1;
    }
    *callable = Py_NewRef(object);
    return 0;
}

/**
 *  @brief Re-enters Python for one progress report, from whichever library thread advances.
 *
 *  Reports are serialized, but nothing guarantees they land on the calling thread, so the GIL is
 *  taken here rather than assumed. A handler answering None continues and a falsy one cancels;
 *  one that raises reports through the unraisable hook and cancels.
 */
static usearch_continuation_t progress_trampoline(size_t completed, size_t total, void* state) {
    PyObject* const callable = (PyObject*)state;
    PyGILState_STATE const gil_state = PyGILState_Ensure();
    PyObject* const completed_object = PyLong_FromSize_t(completed);
    PyObject* const total_object = completed_object ? PyLong_FromSize_t(total) : NULL;
    PyObject* const arguments[2] = {completed_object, total_object};
    PyObject* const verdict = total_object ? PyObject_Vectorcall(callable, arguments, 2, NULL) : NULL;
    int const truth = !verdict ? -1 : verdict == Py_None ? 1 : PyObject_IsTrue(verdict);
    Py_XDECREF(verdict);
    Py_XDECREF(total_object);
    Py_XDECREF(completed_object);
    if (truth < 0) PyErr_WriteUnraisable(callable);
    PyGILState_Release(gil_state);
    return truth > 0 ? usearch_continue_k : usearch_cancel_k;
}

usearch_progress_t usearch_py_progress_registered(PyObject* callable, size_t steps) {
    return (usearch_progress_t) {.callback = callable ? progress_trampoline : NULL, .state = callable, .steps = steps};
}

/**
 *  @brief Re-enters Python for one batch of admission decisions, asking the callable @p state about
 *      each key in turn, from whichever library thread traverses, taking the GIL once per batch.
 *
 *  A predicate that raises reports through the unraisable hook, and its key and the rest of the
 *  batch are rejected.
 */
static void predicate_each_trampoline(usearch_key_t const* keys, usearch_admission_t* admissions, size_t count,
                                      void* state) {
    PyObject* const callable = (PyObject*)state;
    PyGILState_STATE const gil_state = PyGILState_Ensure();
    size_t index = 0;
    for (; index != count; ++index) {
        PyObject* const key_object = usearch_py_key_to_object(keys[index]);
        PyObject* const verdict = key_object ? PyObject_CallOneArg(callable, key_object) : NULL;
        Py_XDECREF(key_object);
        int const truth = verdict ? PyObject_IsTrue(verdict) : -1;
        Py_XDECREF(verdict);
        if (truth < 0) break;
        admissions[index] = truth ? usearch_admit_k : usearch_reject_k;
    }
    if (index != count) PyErr_WriteUnraisable(callable);
    for (; index != count; ++index) admissions[index] = usearch_reject_k;
    PyGILState_Release(gil_state);
}

/** Closes @p view, stolen, so a handler keeping it past its call reads nothing; one still exporting
 *  it reports through the unraisable hook. @return 0 on success, -1 otherwise. */
static int predicate_view_close(PyObject* view, PyObject* handler) {
    if (!view) return 0;
    PyObject* const closed = PyObject_CallMethod(view, "release", NULL);
    Py_DECREF(view);
    if (closed) {
        Py_DECREF(closed);
        return 0;
    }
    PyErr_WriteUnraisable(handler);
    return -1;
}

/**
 *  @brief Re-enters Python for one batch of admission decisions, handing the @c Batch @p state's
 *      handler the keys and the admissions as memoryviews over the library's buffers.
 *
 *  The keys are a read-only "B" view of @p count rows of 16 bytes, and the admissions a writable
 *  "I" view of @p count entries the library pre-filled with rejections. Both close when the handler
 *  returns. A handler that raises, or keeps a view exported past its call, reports through the
 *  unraisable hook, and the whole batch is rejected.
 */
static void predicate_batch_trampoline(usearch_key_t const* keys, usearch_admission_t* admissions, size_t count,
                                       void* state) {
    PyObject* const handler = ((Batch const*)state)->handler;
    PyGILState_STATE const gil_state = PyGILState_Ensure();
    Py_ssize_t keys_shape[2] = {(Py_ssize_t)count, (Py_ssize_t)sizeof(usearch_key_t)};
    Py_ssize_t admissions_shape[1] = {(Py_ssize_t)count};
    Py_buffer keys_buffer = {.buf = (void*)keys,
                             .len = (Py_ssize_t)(count * sizeof(usearch_key_t)),
                             .itemsize = 1,
                             .readonly = 1,
                             .ndim = 2,
                             .format = "B",
                             .shape = keys_shape};
    Py_buffer admissions_buffer = {.buf = admissions,
                                   .len = (Py_ssize_t)(count * sizeof(usearch_admission_t)),
                                   .itemsize = sizeof(usearch_admission_t),
                                   .ndim = 1,
                                   .format = "I",
                                   .shape = admissions_shape};
    PyObject* const keys_view = PyMemoryView_FromBuffer(&keys_buffer);
    PyObject* const admissions_view = keys_view ? PyMemoryView_FromBuffer(&admissions_buffer) : NULL;
    PyObject* const arguments[2] = {keys_view, admissions_view};
    PyObject* const answered = admissions_view ? PyObject_Vectorcall(handler, arguments, 2, NULL) : NULL;
    if (!answered) PyErr_WriteUnraisable(handler);
    Py_XDECREF(answered);
    int const kept = predicate_view_close(keys_view, handler) | predicate_view_close(admissions_view, handler);
    if (!answered || kept)
        for (size_t index = 0; index != count; ++index) admissions[index] = usearch_reject_k;
    PyGILState_Release(gil_state);
}

int usearch_py_predicate_from_object(PyObject* object, PyObject** predicate) {
    if (!object || object == Py_None) return 0;
    if (!PyCallable_Check(object) && !Py_IS_TYPE(object, &BatchType)) {
        PyErr_Format(PyExc_TypeError, "the 'predicate' option takes a callable or a usearch.Batch, got %S",
                     Py_TYPE(object));
        return -1;
    }
    *predicate = Py_NewRef(object);
    return 0;
}

usearch_predicate_t usearch_py_predicate_registered(PyObject* predicate) {
    if (!predicate) return (usearch_predicate_t) {0};
    if (Py_IS_TYPE(predicate, &BatchType))
        return (usearch_predicate_t) {predicate_batch_trampoline, predicate, ((Batch const*)predicate)->cost};
    return (usearch_predicate_t) {predicate_each_trampoline, predicate, usearch_predicate_cost_cheap_k};
}

static char const doc_Batch[] =                                                                     //
    "Batch(handler, /, *, cost=PredicateCost.EXPENSIVE)\n"                                          //
    "\n"                                                                                            //
    "A `predicate=` that answers many keys in one call, for handlers that pay per call, such as\n"  //
    "a lookup in an external store. `handler(keys, admissions)` reads a `(count, 16)` memoryview\n" //
    "of key bytes and writes 1 into a `(count,)` memoryview of admissions for every key it\n"       //
    "admits, the rest staying rejected. Both views are valid only for the call. An expensive\n"     //
    "batch is asked once per traversal round about every candidate the round gathered, and a\n"     //
    "cheap one as candidates arrive. Wraps `usearch_predicate_t`.\n"                                //
    "\n"                                                                                            //
    "Example:\n"                                                                                    //
    "  >>> def even(keys, admissions):\n"                                                           //
    "  ...     for row in range(len(admissions)):\n"                                                //
    "  ...         admissions[row] = keys[row, 15] % 2 == 0\n"                                      //
    "  >>> index.search(queries, 10, predicate=usearch.Batch(even))";

static PyObject* Batch_tp_new(PyTypeObject* type, PyObject* args, PyObject* keywords) {
    PyObject* const cost_object = keywords ? PyDict_GetItemString(keywords, "cost") : NULL;
    if (PyTuple_GET_SIZE(args) != 1 || (keywords && PyDict_GET_SIZE(keywords) != (cost_object != NULL))) {
        PyErr_SetString(PyExc_TypeError, "Batch() takes one positional handler and an optional cost=");
        return NULL;
    }
    PyObject* const handler = PyTuple_GET_ITEM(args, 0);
    if (!PyCallable_Check(handler)) {
        PyErr_Format(PyExc_TypeError, "Batch() takes a callable handler, got %S", Py_TYPE(handler));
        return NULL;
    }
    int cost = usearch_predicate_cost_expensive_k;
    if (cost_object && usearch_py_enum_from_object(cost_object, "cost", &usearch_py_predicate_cost, &cost) != 0)
        return NULL;
    Batch* const batch = (Batch*)type->tp_alloc(type, 0);
    if (!batch) return NULL;
    batch->handler = Py_NewRef(handler);
    batch->cost = (usearch_predicate_cost_t)cost;
    return (PyObject*)batch;
}

static int Batch_traverse(Batch* self, visitproc visit, void* arg) {
    Py_VISIT(self->handler);
    return 0;
}

static int Batch_clear(Batch* self) {
    Py_CLEAR(self->handler);
    return 0;
}

static void Batch_dealloc(Batch* self) {
    PyObject_GC_UnTrack(self);
    Batch_clear(self);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static PyObject* Batch_get_handler(Batch* self, void* closure) { return Py_NewRef(self->handler); }

static PyObject* Batch_get_cost(Batch* self, void* closure) {
    return usearch_py_enum_to_object(&usearch_py_predicate_cost, (int)self->cost);
}

static PyGetSetDef Batch_getset[] = {
    {"handler", (getter)Batch_get_handler, NULL, "The callable taking the keys and the admissions.", NULL},
    {"cost", (getter)Batch_get_cost, NULL, "The `PredicateCost` deciding how many keys one call carries.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

PyTypeObject BatchType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.Batch",
    .tp_doc = doc_Batch,
    .tp_basicsize = sizeof(Batch),
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_new = Batch_tp_new,
    .tp_dealloc = (destructor)Batch_dealloc,
    .tp_traverse = (traverseproc)Batch_traverse,
    .tp_clear = (inquiry)Batch_clear,
    .tp_getset = Batch_getset,
};

#pragma endregion Callbacks

#pragma region GPU Devices

static char const doc_GPUDevice[] = "One GPU this process can drive, as `gpu_devices` lists it.";

static PyStructSequence_Field GPUDevice_fields[] = {
    {"vendor", "The `GPUVendor` whose runtime drives the device."},
    {"vendor_ordinal", "The device's ordinal in its vendor's runtime, as `nvidia-smi` or `rocm-smi` list it."},
    {"gpu_class", "The `GPUClass` whose kernels run on it, or None for one this build has no kernels for."},
    {"compute_units", "Streaming multiprocessors, compute units or GPU cores."},
    {"memory_bytes", "Device memory in bytes, or the working set Metal recommends for unified memory."},
    {"name", "The vendor's own name for the device."},
    {NULL, NULL},
};

PyStructSequence_Desc usearch_py_gpu_device_desc = {"usearch.GPUDevice", doc_GPUDevice, GPUDevice_fields, 6};

PyTypeObject GPUDeviceType;

/** Lists the GPUs of @p listed as a tuple of @c GPUDevice; a new reference, or NULL. */
static PyObject* gpu_devices_to_tuple(usearch_gpu_device_t const* listed, size_t count) {
    PyObject* const devices = PyTuple_New((Py_ssize_t)count);
    for (size_t position = 0; devices && position != count; ++position) {
        usearch_gpu_device_t const* const device = &listed[position];
        PyObject* fields[6] = {
            usearch_py_class_to_object(&usearch_py_gpu_vendor, device->vendor),
            PyLong_FromUnsignedLong(device->vendor_ordinal),
            usearch_py_class_to_object(&usearch_py_gpu_class, device->gpu_class),
            PyLong_FromUnsignedLong(device->compute_units),
            PyLong_FromUnsignedLongLong(device->memory_bytes),
            PyUnicode_FromString(device->name),
        };
        PyObject* const item = usearch_py_struct_sequence_steal(&GPUDeviceType, fields, 6);
        if (!item) {
            Py_DECREF(devices);
            return NULL;
        }
        PyTuple_SET_ITEM(devices, (Py_ssize_t)position, item);
    }
    return devices;
}

/** Lists and opens every GPU this process can drive; a new tuple, or NULL with an exception set. */
static PyObject* gpu_devices_list(void) {
    size_t count = 0;
    usearch_outcome_t outcome = {0};
    usearch_gpu_devices_t arguments = {.outcome = &outcome, .devices_count = &count};
    Py_BEGIN_ALLOW_THREADS;
    usearch_gpu_devices(&arguments);
    Py_END_ALLOW_THREADS;
    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    usearch_gpu_device_t* const listed = (usearch_gpu_device_t*)PyMem_Calloc(count, sizeof(usearch_gpu_device_t));
    if (!listed) return PyErr_NoMemory();
    // The listing never changes within a process, so the second call fills what the first counted
    arguments = (usearch_gpu_devices_t) {.outcome = &outcome, .devices = listed, .devices_capacity = count};
    usearch_gpu_devices(&arguments);
    PyObject* const devices = usearch_py_raise_on_outcome(&outcome) == 0 ? gpu_devices_to_tuple(listed, count) : NULL;
    PyMem_Free(listed);
    return devices;
}

char const doc_device_from_name[] =                                                            //
    "device_from_name(name, /) -> int\n"                                                       //
    "\n"                                                                                       //
    "The position in `gpu_devices` of the GPU its vendor's runtime calls `cuda:N`, `rocm:N`\n" //
    "or `metal:N`, opening none. Raises `InvalidArgumentError` on any other spelling and\n"    //
    "`DeviceError` on a GPU this process cannot drive. Calls `usearch_device_from_name`.";

PyObject* api_device_from_name(PyObject* self, PyObject* name) {
    if (!PyUnicode_Check(name)) return PyErr_Format(PyExc_TypeError, "a GPU's name is a str, got %S", Py_TYPE(name));
    Py_ssize_t length = 0;
    char const* const text = PyUnicode_AsUTF8AndSize(name, &length);
    if (!text) return NULL;
    int32_t position = 0;
    usearch_status_t const status = position_from_name(text, length, &position);
    if (status != usearch_status_success_k)
        return usearch_py_raise(status, "the name spells no GPU this process drives"), NULL;
    return PyLong_FromLong(position);
}

#pragma endregion GPU Devices

#pragma region Executors

static char const doc_Executor[] =                                                           //
    "Executor\n"                                                                             //
    "\n"                                                                                     //
    "The workers a verb runs on, shared across indexes.\n"                                   //
    "\n"                                                                                     //
    "An executor owns host threads or device streams; an index owns entries. Keeping them\n" //
    "apart is what lets one pool serve several indexes, and what makes the cost of\n"        //
    "spawning visible at the line that spawns rather than hidden in a constructor.\n"        //
    "\n"                                                                                     //
    "Construct one through the residency it drives - `for_ram`, `for_vram` or\n"             //
    "`for_nvme` - since each spawns something different and takes different arguments.\n"    //
    "Its residency must match that of every index it is handed to. A receiver names it:\n"   //
    "`index.on(executor)` blocks on it, `index.deferred(executor)` submits to it. One\n"     //
    "call holds it at a time, and nothing queues: a second call raises `ContendedError`,\n"  //
    "a deferred one once waited for. A deferred call on a caller-exclusive pool runs on\n"   //
    "the pool's thread 0, so polling alone finishes it, while a single thread or a VRAM\n"   //
    "executor runs it at submission. Leaving a `with` block closes it: receivers naming\n"   //
    "it refuse calls afterwards, its threads are released, and results in its arenas stay\n" //
    "readable.\n"                                                                            //
    "\n"                                                                                     //
    "Example:\n"                                                                             //
    "  >>> from array import array\n"                                                        //
    "  >>> pool = usearch.Executor.for_ram(threads=8)\n"                                     //
    "  >>> index = usearch.DenseIndex.init_ram(dimensions=4)\n"                              //
    "  >>> index.reserve(1)\n"                                                               //
    "  >>> index.on(pool).insert([1], array('d', [0.1, 0.2, 0.3, 0.4]))\n"                   //
    "  >>> pool.drain(usearch.Mood.PARKED)";

/**
 *  @brief Wraps a fresh handle, or frees it when no memory is left.
 *  @return A new reference, or NULL with an exception set.
 */
static PyObject* executor_adopt(PyTypeObject* type, usearch_executor_t handle) {
    Executor* const executor = (Executor*)type->tp_alloc(type, 0);
    if (!executor) {
        usearch_executor_free(handle);
        return NULL;
    }
    executor->handle = handle;
    return (PyObject*)executor;
}

static PyObject* Executor_tp_new(PyTypeObject* type, PyObject* args, PyObject* keywords) {
    PyErr_SetString(PyExc_TypeError, "Executor is built through Executor.for_ram(), .for_vram() or .for_nvme()");
    return NULL;
}

static void Executor_dealloc(Executor* executor) {
    // Every Arena holds its Executor, so no Arena outlives the threads this frees
    Py_BEGIN_ALLOW_THREADS;
    usearch_executor_free(executor->handle);
    Py_END_ALLOW_THREADS;
    Py_TYPE(executor)->tp_free((PyObject*)executor);
}

static char const doc_Executor_close[] =                                                            //
    "close() -> None\n"                                                                             //
    "\n"                                                                                            //
    "Stops the executor serving verbs, so a receiver naming it refuses calls afterwards, waits\n"   //
    "out the call running on it, then releases its threads, devices and queues, while results in\n" //
    "its arenas stay readable. Closing twice is safe, and leaving a `with` block closes it.\n"      //
    "Raises `DeviceError`, the executor closed all the same, if a device could not finish its\n"    //
    "work. Never close it from a callback of its own call: the thread serving that call raises\n"   //
    "`ContendedError`, the executor left open, and any other waits forever. Calls\n"                //
    "`usearch_executor_close`.";

static PyObject* Executor_close(PyObject* self, PyObject* unused) {
    usearch_outcome_t outcome = {0};
    usearch_executor_close_t arguments = {.executor = ((Executor*)self)->handle, .outcome = &outcome};
    // The close waits for a call whose callbacks may need the GIL
    Py_BEGIN_ALLOW_THREADS;
    usearch_executor_close(&arguments);
    Py_END_ALLOW_THREADS;
    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject* Executor_enter(PyObject* self, PyObject* unused) { return Py_NewRef(self); }

static PyObject* Executor_exit(PyObject* self, PyObject* const* args, Py_ssize_t count) {
    return Executor_close(self, NULL);
}

int usearch_py_executor_from_object(PyObject* object, usearch_executor_t* executor) {
    if (!PyObject_TypeCheck(object, &ExecutorType)) {
        PyErr_Format(PyExc_TypeError, "expected an Executor, got %S", Py_TYPE(object));
        return -1;
    }
    *executor = ((Executor*)object)->handle;
    return 0;
}

int usearch_py_optional_executor_from_object(PyObject* object, usearch_executor_t* executor) {
    *executor = NULL;
    return !object || object == Py_None ? 0 : usearch_py_executor_from_object(object, executor);
}

static char const doc_Executor_for_ram[] =                                                      //
    "``for_ram(threads=0, *, memory_domains=None, cpu_class_ceiling=None, scratch_limit=0)``\n" //
    "\n"                                                                                        //
    "Spawns host worker threads for a RAM-resident index.\n"                                    //
    "Calls `usearch_executor_for_ram`.\n"                                                       //
    "\n"                                                                                        //
    "Args:\n"                                                                                   //
    "  threads (int, optional): Workers to spawn; 0 derives from the hardware.\n"               //
    "  memory_domains (Sequence[int], optional): NUMA node IDs the workers stay local\n"        //
    "    to; None derives every node the process may allocate on.\n"                            //
    "  cpu_class_ceiling (CPUClass, optional): The newest class the threads wait with, never\n" //
    "    limiting an index; a class the machine lacks narrows, and None sets no ceiling.\n"     //
    "  scratch_limit (int, optional): The ceiling on each worker's scratch bytes, past which\n" //
    "    a call raises out of memory; 0 takes 1 GiB.\n"                                         //
    "\n"                                                                                        //
    "Example:\n"                                                                                //
    "  >>> with usearch.Executor.for_ram(threads=8) as pool:\n"                                 //
    "  ...     pool.drain()";

static PyObject* Executor_for_ram(PyTypeObject* type, PyObject* const* args, Py_ssize_t positional_args_count,
                                  PyObject* args_names_tuple) {
    PyObject *threads_object, *memory_domains_object, *cpu_class_ceiling_object, *scratch_limit_object;
    usearch_py_argument_t const arguments[] = {
        {"threads", &threads_object},
        {"memory_domains", &memory_domains_object},
        {"cpu_class_ceiling", &cpu_class_ceiling_object},
        {"scratch_limit", &scratch_limit_object},
    };
    size_t threads = 0, scratch_limit = 0;
    int cpu_class_ceiling = usearch_cpu_class_unknown_k;
    int32_t* memory_domains = NULL;
    size_t memory_domains_count = 0;
    if (usearch_py_arguments_parse("for_ram", args, positional_args_count, args_names_tuple, 0, 1, arguments,
                                   usearch_py_table_size_(arguments)) != 0 ||
        usearch_py_size_from_object(threads_object, "threads", &threads) != 0 ||
        usearch_py_size_from_object(scratch_limit_object, "scratch_limit", &scratch_limit) != 0 ||
        usearch_py_class_from_object(cpu_class_ceiling_object, "cpu_class_ceiling", &usearch_py_cpu_class,
                                     &cpu_class_ceiling) != 0 ||
        usearch_py_ordinals_from_object(memory_domains_object, "memory_domains", &memory_domains,
                                        &memory_domains_count) != 0)
        return NULL;

    usearch_executor_t handle = NULL;
    usearch_outcome_t outcome = {0};
    usearch_executor_for_ram_t executor_arguments = {.executor = &handle,
                                                     .outcome = &outcome,
                                                     .ram = {memory_domains, memory_domains_count},
                                                     .cpu_class_ceiling = (usearch_cpu_class_t)cpu_class_ceiling,
                                                     .threads = threads,
                                                     .scratch_limit = scratch_limit};
    Py_BEGIN_ALLOW_THREADS;
    usearch_executor_for_ram(&executor_arguments);
    Py_END_ALLOW_THREADS;
    PyMem_Free(memory_domains);

    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    return executor_adopt(type, handle);
}

static char const doc_Executor_for_vram[] =                                                          //
    "for_vram(*, devices=None, gpu_class_ceiling=None, scratch_limit=0) -> Executor\n"               //
    "\n"                                                                                             //
    "Opens one non-blocking stream per device for a VRAM-resident index, created and\n"              //
    "destroyed with the executor.\n"                                                                 //
    "\n"                                                                                             //
    "Takes no thread count: a single host thread drives every stream, so the width of\n"             //
    "the pool is the device list rather than a worker count.\n"                                      //
    "Calls `usearch_executor_for_vram`.\n"                                                           //
    "\n"                                                                                             //
    "Args:\n"                                                                                        //
    "  devices (Sequence[int | str | GPUDevice], optional): GPUs to drive, as\n"                     //
    "    names such as 'cuda:0'; None drives every listed device of the first vendor with a\n"       //
    "    known class.\n"                                                                             //
    "  gpu_class_ceiling (GPUClass, optional): Limits which devices it accepts, all of which must\n" //
    "    load one class at or under it, while an index names its own; None means no ceiling.\n"      //
    "  scratch_limit (int, optional): The ceiling on each stream's run of scratch and output\n"      //
    "    bytes, per device, past which a call raises out of memory; 0 lets it grow.\n"               //
    "\n"                                                                                             //
    "Example:\n"                                                                                     //
    "  >>> pool = usearch.Executor.for_vram(devices=['cuda:0', 'cuda:1'])   # doctest: +SKIP";

static PyObject* Executor_for_vram(PyTypeObject* type, PyObject* const* args, Py_ssize_t positional_args_count,
                                   PyObject* args_names_tuple) {
    PyObject *devices_object, *gpu_class_ceiling_object, *scratch_limit_object;
    usearch_py_argument_t const arguments[] = {
        {"devices", &devices_object},
        {"gpu_class_ceiling", &gpu_class_ceiling_object},
        {"scratch_limit", &scratch_limit_object},
    };
    int gpu_class_ceiling = usearch_gpu_class_unknown_k;
    int32_t* devices = NULL;
    size_t devices_count = 0, scratch_limit = 0;
    if (usearch_py_arguments_parse("for_vram", args, positional_args_count, args_names_tuple, 0, 0, arguments,
                                   usearch_py_table_size_(arguments)) != 0 ||
        usearch_py_size_from_object(scratch_limit_object, "scratch_limit", &scratch_limit) != 0 ||
        usearch_py_class_from_object(gpu_class_ceiling_object, "gpu_class_ceiling", &usearch_py_gpu_class,
                                     &gpu_class_ceiling) != 0 ||
        usearch_py_devices_from_object(devices_object, &devices, &devices_count) != 0)
        return NULL;

    usearch_executor_t handle = NULL;
    usearch_outcome_t outcome = {0};
    usearch_executor_for_vram_t executor_arguments = {.executor = &handle,
                                                      .outcome = &outcome,
                                                      .vram = {devices, devices_count},
                                                      .gpu_class_ceiling = (usearch_gpu_class_t)gpu_class_ceiling,
                                                      .scratch_limit = scratch_limit};
    Py_BEGIN_ALLOW_THREADS;
    usearch_executor_for_vram(&executor_arguments);
    Py_END_ALLOW_THREADS;
    PyMem_Free(devices);

    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    return executor_adopt(type, handle);
}

static char const doc_Executor_for_nvme[] =                                                                //
    "``for_nvme(threads=0, *, paths=None, memory_domains=None, cpu_class_ceiling=None, nvme_class=None,\n" //
    "scratch_limit=0)``\n"                                                                                 //
    "\n"                                                                                                   //
    "Opens one submission ring per worker for an NVMe-resident index.\n"                                   //
    "Calls `usearch_executor_for_nvme`.\n"                                                                 //
    "\n"                                                                                                   //
    "Args:\n"                                                                                              //
    "  threads (int, optional): Rings to open; 0 derives from the hardware.\n"                             //
    "  paths (Sequence[str | bytes | PathLike], optional): Devices or directories to\n"                    //
    "    stripe shards across; None leaves every shard where its manifest points. A\n"                     //
    "    path may name a kernel device, a transport identifier, or a FUSE mount.\n"                        //
    "  memory_domains (Sequence[int], optional): NUMA node IDs the workers and their scratch\n"            //
    "    sit on, the first winning; None takes the devices' node.\n"                                       //
    "  cpu_class_ceiling (CPUClass, optional): The newest class the threads wait with, never\n"            //
    "    limiting an index; a class the machine lacks narrows, and None sets no ceiling.\n"                //
    "  nvme_class (NVMEClass, optional): The engine to submit through; None derives\n"                     //
    "    the newest the host and the media admit.\n"                                                       //
    "  scratch_limit (int, optional): The ceiling on each worker's scratch bytes, past which\n"            //
    "    a call raises out of memory; 0 takes 1 GiB.\n"                                                    //
    "\n"                                                                                                   //
    "Example:\n"                                                                                           //
    "  >>> pool = usearch.Executor.for_nvme(threads=8, paths=['/mnt/nvme0'])  # doctest: +SKIP";

static PyObject* Executor_for_nvme(PyTypeObject* type, PyObject* const* args, Py_ssize_t positional_args_count,
                                   PyObject* args_names_tuple) {
    PyObject *threads_object, *paths_object, *memory_domains_object, *nvme_class_object, *cpu_class_ceiling_object,
        *scratch_limit_object;
    usearch_py_argument_t const arguments[] = {
        {"threads", &threads_object},
        {"paths", &paths_object},
        {"memory_domains", &memory_domains_object},
        {"cpu_class_ceiling", &cpu_class_ceiling_object},
        {"nvme_class", &nvme_class_object},
        {"scratch_limit", &scratch_limit_object},
    };
    size_t threads = 0, scratch_limit = 0;
    int nvme_class = usearch_nvme_class_unknown_k, cpu_class_ceiling = usearch_cpu_class_unknown_k;
    usearch_py_paths_t paths = {0};
    int32_t* memory_domains = NULL;
    size_t memory_domains_count = 0;
    if (usearch_py_arguments_parse("for_nvme", args, positional_args_count, args_names_tuple, 0, 1, arguments,
                                   usearch_py_table_size_(arguments)) != 0 ||
        usearch_py_size_from_object(threads_object, "threads", &threads) != 0 ||
        usearch_py_size_from_object(scratch_limit_object, "scratch_limit", &scratch_limit) != 0 ||
        (nvme_class_object && nvme_class_object != Py_None &&
         usearch_py_enum_from_object(nvme_class_object, "nvme_class", &usearch_py_nvme_class, &nvme_class) != 0) ||
        (cpu_class_ceiling_object && cpu_class_ceiling_object != Py_None &&
         usearch_py_enum_from_object(cpu_class_ceiling_object, "cpu_class_ceiling", &usearch_py_cpu_class,
                                     &cpu_class_ceiling) != 0) ||
        usearch_py_ordinals_from_object(memory_domains_object, "memory_domains", &memory_domains,
                                        &memory_domains_count) != 0 ||
        usearch_py_paths_from_object(paths_object, &paths) != 0) {
        PyMem_Free(memory_domains);
        return NULL;
    }

    usearch_executor_t handle = NULL;
    usearch_outcome_t outcome = {0};
    usearch_executor_for_nvme_t executor_arguments = {.executor = &handle,
                                                      .outcome = &outcome,
                                                      .nvme = {paths.views, paths.count},
                                                      .ram = {memory_domains, memory_domains_count},
                                                      .cpu_class_ceiling = (usearch_cpu_class_t)cpu_class_ceiling,
                                                      .threads = threads,
                                                      .nvme_class = (usearch_nvme_class_t)nvme_class,
                                                      .scratch_limit = scratch_limit};
    Py_BEGIN_ALLOW_THREADS;
    usearch_executor_for_nvme(&executor_arguments);
    Py_END_ALLOW_THREADS;
    usearch_py_paths_release(&paths);
    PyMem_Free(memory_domains);

    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    return executor_adopt(type, handle);
}

static char const doc_Executor_drain[] =                                                   //
    "drain(mood=Mood.PARKED) -> None\n"                                                    //
    "\n"                                                                                   //
    "Waits until no call holds this executor, then sets what it does with its workers\n"   //
    "until the next call; the last drain wins. It only waits, never runs a call itself.\n" //
    "Calls `usearch_executor_drain`.\n"                                                    //
    "\n"                                                                                   //
    "Args:\n"                                                                              //
    "  mood (Mood, optional): `Mood.PARKED` lets idle workers sleep, so the next call\n"   //
    "    pays a wake-up; `Mood.SPINNING` keeps them hot, trading power for the next\n"     //
    "    call's latency.\n"                                                                //
    "\n"                                                                                   //
    "Raises:\n"                                                                            //
    "  Error: What befell the executor itself, such as a lost device; every call\n"        //
    "    reports its own failure through its own verb.";

static PyObject* Executor_drain(Executor* executor, PyObject* const* args, Py_ssize_t positional_args_count,
                                PyObject* args_names_tuple) {
    PyObject* mood_object;
    usearch_py_argument_t const arguments[] = {{"mood", &mood_object}};
    int mood = usearch_mood_parked_k;
    usearch_executor_t handle = NULL;
    if (usearch_py_arguments_parse("drain", args, positional_args_count, args_names_tuple, 0, 1, arguments,
                                   usearch_py_table_size_(arguments)) != 0 ||
        (mood_object && usearch_py_enum_from_object(mood_object, "mood", &usearch_py_mood, &mood) != 0) ||
        usearch_py_executor_from_object((PyObject*)executor, &handle) != 0)
        return NULL;

    usearch_outcome_t outcome = {0};
    usearch_executor_drain_t drain_arguments = {.executor = handle, .outcome = &outcome, .mood = (usearch_mood_t)mood};
    Py_BEGIN_ALLOW_THREADS;
    usearch_executor_drain(&drain_arguments);
    Py_END_ALLOW_THREADS;
    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject* Executor_repr(Executor* executor) {
    return PyUnicode_FromFormat("usearch.Executor(at=%p)", (void*)executor->handle);
}

static PyObject* Executor_get_residency(Executor* executor, void* closure) {
    return usearch_py_enum_to_object(&usearch_py_residency, usearch_executor_residency(executor->handle));
}

static PyGetSetDef Executor_getset[] = {
    {"residency", (getter)Executor_get_residency, NULL,
     "The `Residency` its calls compute in, closed or not. Calls `usearch_executor_residency`.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyMethodDef Executor_methods[] = {
    {"for_ram", (PyCFunction)Executor_for_ram, usearch_py_method_flags_k | METH_CLASS, doc_Executor_for_ram},    //
    {"for_vram", (PyCFunction)Executor_for_vram, usearch_py_method_flags_k | METH_CLASS, doc_Executor_for_vram}, //
    {"for_nvme", (PyCFunction)Executor_for_nvme, usearch_py_method_flags_k | METH_CLASS, doc_Executor_for_nvme}, //
    {"drain", (PyCFunction)Executor_drain, usearch_py_method_flags_k, doc_Executor_drain},                       //
    {"close", (PyCFunction)Executor_close, METH_NOARGS, doc_Executor_close},                                     //
    {"__enter__", (PyCFunction)Executor_enter, METH_NOARGS, NULL},                                               //
    {"__exit__", (PyCFunction)Executor_exit, METH_FASTCALL, NULL},                                               //
    {NULL, NULL, 0, NULL},
};

PyTypeObject ExecutorType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.Executor",
    .tp_doc = doc_Executor,
    .tp_basicsize = sizeof(Executor),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = Executor_tp_new,
    .tp_dealloc = (destructor)Executor_dealloc,
    .tp_methods = Executor_methods,
    .tp_getset = Executor_getset,
    .tp_repr = (reprfunc)Executor_repr,
};

#pragma endregion Executors

#pragma region Arena Buffers

/** Orders the first stream of @p arena 's executor after the consumer's @p stream, if any. */
static usearch_status_t arena_follow(Arena* arena, void* stream) {
    if (!stream) return usearch_status_success_k;
    usearch_outcome_t outcome = {0};
    usearch_executor_follow_t follow = {
        .executor = arena->executor ? arena->executor->handle : NULL,
        .position = 0,
        .stream = stream,
        .outcome = &outcome,
    };
    usearch_executor_follow(&follow);
    return outcome.status;
}

/** Pushes the exports @p first through @p last onto the @c unfollowed stack of @p arena. */
static void arena_push_unfollowed(Arena* arena, arena_buffer_dlpack_t* first, arena_buffer_dlpack_t* last) {
    last->next = atomic_load(&arena->unfollowed);
    // A plain exchange would publish the chain before its last link points at what was below.
    while (!atomic_compare_exchange_weak(&arena->unfollowed, &last->next, first)) {}
}

/** What names the GPUs of @p device before their ordinal, as in "cuda:1". */
static char const* dlpack_vendor_name(DLDevice device) { return device.device_type == kDLCUDA ? "cuda" : "rocm"; }

/** The DLPack device of the outputs of @p arena : CUDA and ROCm memory by the numbers DLPack shares
 *  with Arrow, and all the host may read as @c kDLCPU, page-locked memory included, as PyTorch
 *  refuses @c kDLCUDAHost. */
static DLDevice arena_dlpack_device(PyObject* arena) {
    int32_t type = 0;
    int64_t ordinal = 0;
    usearch_arena_device(((Arena*)arena)->handle, &type, &ordinal);
    if (type != ARROW_DEVICE_CUDA && type != ARROW_DEVICE_ROCM) return (DLDevice) {kDLCPU, 0};
    return (DLDevice) {(DLDeviceType)type, (int32_t)ordinal};
}

static int ArenaBuffer_getbuffer(ArenaBuffer* self, Py_buffer* view, int flags) {
    view->obj = NULL;
    // The arena refuses every call until the view is released, so no rewind reaches its memory.
    if (usearch_py_view_hold((PyObject*)self) != 0) return -1;
    // Memory the host may not read has no host address, so the buffer protocol refuses it.
    DLDevice const device = arena_dlpack_device(self->arena);
    if (device.device_type != kDLCPU) {
        usearch_py_view_release((PyObject*)self);
        PyErr_Format(PyExc_BufferError,
                     "the host may not read the memory of %s:%d; read `__dlpack__` or land it in a RAM arena",
                     dlpack_vendor_name(device), device.device_id);
        return -1;
    }
    Py_ssize_t bytes = self->item_bytes;
    for (int axis = 0; axis != self->rank; ++axis) bytes *= self->shape[axis];
    view->obj = Py_NewRef((PyObject*)self);
    view->buf = (void*)self->data;
    view->len = bytes;
    view->readonly = 0;
    // The item size describes the cells the shape counts, whether or not the consumer asked for their format.
    view->itemsize = self->item_bytes;
    view->format = (flags & PyBUF_FORMAT) == PyBUF_FORMAT ? (char*)self->format : NULL;
    view->ndim = self->rank;
    view->shape = (flags & PyBUF_ND) == PyBUF_ND ? self->shape : NULL;
    view->strides = (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? self->strides : NULL;
    view->suboffsets = NULL;
    view->internal = NULL;
    return 0;
}

static void ArenaBuffer_releasebuffer(ArenaBuffer* self, Py_buffer* view) {
    usearch_arena_release_outputs(usearch_py_arena_handle(self->arena));
}

/** A tuple of the first @p rank of @p extents; a new reference, or NULL. */
static PyObject* extents_to_tuple(Py_ssize_t const* extents, int rank) {
    PyObject* const tuple = PyTuple_New(rank);
    for (int axis = 0; tuple && axis != rank; ++axis) {
        PyObject* const extent = PyLong_FromSsize_t(extents[axis]);
        if (!extent) {
            Py_DECREF(tuple);
            return NULL;
        }
        PyTuple_SET_ITEM(tuple, axis, extent);
    }
    return tuple;
}

/** Where a buffer of no bytes points, since a call with nothing to report leaves its output null
 *  while a host consumer expects an address. */
static char const empty_output_k[1] = {0};

/** The address of @p buffer on @p device: NULL for no bytes anywhere but in host memory. */
static void* arena_buffer_address_on(ArenaBuffer const* buffer, DLDevice device) {
    return device.device_type != kDLCPU && buffer->data == empty_output_k ? NULL : (void*)buffer->data;
}

/** Writes the DLPack device of @p buffer ; 0, or -1 raising once its arena is closed or reused. */
static int arena_buffer_dlpack_device(ArenaBuffer* buffer, DLDevice* device) {
    if (usearch_py_view_hold((PyObject*)buffer) != 0) return -1;
    *device = arena_dlpack_device(buffer->arena);
    usearch_py_view_release((PyObject*)buffer);
    return 0;
}

static PyObject* ArenaBuffer_get_cuda_array_interface(ArenaBuffer* self, void* closure) {
    DLDevice device;
    if (arena_buffer_dlpack_device(self, &device) != 0) return NULL;
    // The interface is CUDA's own, so it describes CUDA device memory alone.
    if (device.device_type != kDLCUDA) {
        PyErr_SetString(PyExc_AttributeError, "only CUDA device memory exports `__cuda_array_interface__`");
        return NULL;
    }
    char const kind = strchr("bhilqn", *self->format) ? 'i' : strchr("efd", *self->format) ? 'f' : 'u';
    char const typestr[3] = {self->item_bytes == 1 ? '|' : '<', kind, (char)('0' + self->item_bytes)};
    PyObject* const address = PyLong_FromVoidPtr(arena_buffer_address_on(self, device));
    PyObject* const data = address ? PyTuple_Pack(2, address, Py_False) : NULL;
    Py_XDECREF(address);
    PyObject* const array_interface = data ? PyDict_New() : NULL;
    if (!array_interface) {
        Py_XDECREF(data);
        return NULL;
    }
    if (usearch_py_dict_steal_item(array_interface, "data", data) != 0 ||
        usearch_py_dict_steal_item(array_interface, "shape", extents_to_tuple(self->shape, self->rank)) != 0 ||
        usearch_py_dict_steal_item(array_interface, "strides", extents_to_tuple(self->strides, self->rank)) != 0 ||
        usearch_py_dict_steal_item(array_interface, "typestr", PyUnicode_FromStringAndSize(typestr, 3)) != 0 ||
        usearch_py_dict_steal_item(array_interface, "version", PyLong_FromLong(3)) != 0) {
        Py_DECREF(array_interface);
        return NULL;
    }
    // The dictionary has no release, so each read counts against the arena until this view dies.
    if (usearch_py_view_hold((PyObject*)self) != 0) {
        Py_DECREF(array_interface);
        return NULL;
    }
    atomic_fetch_add(&self->cuda_array_interface_reads, 1);
    return array_interface;
}

/** The DLPack type of the items in @p buffer : the stored dtype for rows DLPack spells, else the
 *  buffer format's. */
static DLDataType arena_buffer_dlpack_type(ArenaBuffer const* buffer) {
    switch (buffer->rows.dtype) {
    case usearch_dtype_bf16_k: return (DLDataType) {kDLBfloat, 16, 1};
    case usearch_dtype_e4m3_k: return (DLDataType) {kDLFloat8_e4m3fn, 8, 1};
    case usearch_dtype_e5m2_k: return (DLDataType) {kDLFloat8_e5m2, 8, 1};
    default: break;
    }
    uint8_t const bits = (uint8_t)(buffer->item_bytes * 8);
    switch (*buffer->format) {
    case 'd':
    case 'f':
    case 'e': return (DLDataType) {kDLFloat, bits, 1};
    case 'b':
    case 'i': return (DLDataType) {kDLInt, bits, 1};
    case '?': return (DLDataType) {kDLBool, bits, 1};
    default: return (DLDataType) {kDLUInt, bits, 1};
    }
}

/** Releases the export's hold, or leaves it for the arena's next user to follow and release, with
 *  the interpreter taken, as consumers such as PyTorch delete tensors from threads without it. */
static void arena_buffer_dlpack_release(arena_buffer_dlpack_t* export) {
    PyGILState_STATE const interpreter = PyGILState_Ensure();
    // The consumer's kernels may still read the memory, so the arena's stream waits for them first
    ArenaBuffer* const owner = export->owner;
    Arena* const arena = (Arena*)owner->arena;
    if (arena_follow(arena, export->consumer_stream) != usearch_status_success_k)
        // A busy or closed executor follows none: the hold stands for the arena's next user
        // to follow, and the owner goes, as the stack must not keep the arena alive
        arena_push_unfollowed(arena, export, export);
    else {
        usearch_arena_release_outputs(arena->handle);
        PyMem_Free(export);
    }
    Py_DECREF(owner);
    PyGILState_Release(interpreter);
}

static void arena_buffer_dlpack_legacy_deleter(DLManagedTensor* tensor) {
    arena_buffer_dlpack_release((arena_buffer_dlpack_t*)tensor->manager_ctx);
}

static void arena_buffer_dlpack_versioned_deleter(DLManagedTensorVersioned* tensor) {
    arena_buffer_dlpack_release((arena_buffer_dlpack_t*)tensor->manager_ctx);
}

static void arena_buffer_dlpack_capsule_free(PyObject* capsule) {
    // A consumer renames the capsule it takes and deletes the tensor itself.
    if (PyCapsule_IsValid(capsule, "dltensor")) {
        DLManagedTensor* const tensor = (DLManagedTensor*)PyCapsule_GetPointer(capsule, "dltensor");
        tensor->deleter(tensor);
    }
    else if (PyCapsule_IsValid(capsule, "dltensor_versioned")) {
        DLManagedTensorVersioned* const tensor = (DLManagedTensorVersioned*)PyCapsule_GetPointer(capsule,
                                                                                                 "dltensor_versioned");
        tensor->deleter(tensor);
    }
}

/**
 *  @brief Checks the @p stream a consumer passes for outputs of @p arena on @p device, as the
 *      DLPack standard spells it, and that a stream handle sits on the arena's device.
 *  @param[out] consumer_stream The stream the consumer's kernels read on, None being the default
 *      one, or NULL for -1 and in host memory.
 *  @return 0, or -1 raising.
 */
static int dlpack_stream_check(PyObject* stream, PyObject* arena, DLDevice device, void** consumer_stream) {
    *consumer_stream = NULL;
    if (!stream) stream = Py_None;
    int const cuda = device.device_type == kDLCUDA;
    int const rocm = device.device_type == kDLROCM;
    long long const default_stream = cuda ? 1 : rocm ? 0 : -1;
    if (stream != Py_None && (!PyLong_Check(stream) || PyBool_Check(stream))) {
        PyErr_Format(PyExc_TypeError, "stream must be an integer or None, got %S", Py_TYPE(stream));
        return -1;
    }
    int overflowed = 0;
    long long const handle = stream == Py_None ? default_stream : PyLong_AsLongLongAndOverflow(stream, &overflowed);
    if (handle == -1 && PyErr_Occurred()) return -1;
    if (handle == -1 && !overflowed) return 0;
    // CUDA's 2 names the stream of whichever thread asks, and the consumer may delete on another
    if (!(cuda || rocm) || overflowed < 0 || (!overflowed && handle <= 2 && handle != default_stream)) {
        PyErr_Format(PyExc_ValueError, "stream %S cannot be followed on DLPack device (%d, %d)", stream,
                     (int)device.device_type, (int)device.device_id);
        return -1;
    }
    // Both runtimes name the default stream 1 too, while a follow takes no null
    void* const named = handle == default_stream ? (void*)1 : PyLong_AsVoidPtr(stream);
    if (!named) return -1;
    Executor* const executor = (Executor*)((Arena*)arena)->executor;
    // Default streams pass on any device, while a closed executor, following none, refuses all
    usearch_outcome_t outcome = {0};
    usearch_executor_accepts_t accepts = {.executor = executor ? executor->handle : NULL,
                                          .position = 0,
                                          .stream = named,
                                          .outcome = &outcome};
    usearch_executor_accepts(&accepts);
    if (outcome.status == usearch_status_config_mismatch_k) {
        PyErr_Format(PyExc_ValueError, "stream %S sits on another device than the outputs", stream);
        return -1;
    }
    if (usearch_py_raise_on_outcome(&outcome) != 0) return -1;
    *consumer_stream = named;
    return 0;
}

static char const doc_ArenaBuffer_dlpack[] =                                                      //
    "__dlpack__(self, /, *, stream=None, max_version=None, dl_device=None, copy=None)\n"          //
    "\n"                                                                                          //
    "Exports the output as a DLPack tensor in place, on the host or the arena's device, and\n"    //
    "holds the arena until the consumer deletes it. Python-only.\n"                               //
    "\n"                                                                                          //
    "Args:\n"                                                                                     //
    "  stream (int, optional): The consumer's stream: a handle on the output's device, or its\n"  //
    "    default stream as None, 1 on CUDA or 0 on ROCm. Once the consumer deletes the tensor,\n" //
    "    the arena's next call waits for the work queued on that stream, and for none after\n"    //
    "    -1. CUDA's per-thread stream, 2, raises `ValueError`, as another thread may delete.\n"   //
    "  max_version (tuple[int, int], optional): A major of 1 or more asks for a versioned\n"      //
    "    capsule.\n"                                                                              //
    "  dl_device (tuple[int, int], optional): Must name the device `__dlpack_device__` does.\n"   //
    "  copy (bool, optional): True raises `BufferError`, as the export never copies.";

static PyObject* ArenaBuffer_dlpack(ArenaBuffer* self, PyObject* const* args, Py_ssize_t positional_args_count,
                                    PyObject* args_names_tuple) {
    PyObject *stream_object = NULL, *max_version_object = NULL, *device_object = NULL, *copy_object = NULL;
    usearch_py_argument_t const arguments[] = {{"stream", &stream_object},
                                               {"max_version", &max_version_object},
                                               {"dl_device", &device_object},
                                               {"copy", &copy_object}};
    if (usearch_py_arguments_parse("__dlpack__", args, positional_args_count, args_names_tuple, 0, 0, arguments,
                                   usearch_py_table_size_(arguments)) != 0)
        return NULL;
    DLDevice device;
    if (arena_buffer_dlpack_device(self, &device) != 0) return NULL;
    void* consumer_stream = NULL;
    if (dlpack_stream_check(stream_object, self->arena, device, &consumer_stream) != 0) return NULL;
    if (copy_object && copy_object != Py_None) {
        int const copy = PyObject_IsTrue(copy_object);
        if (copy < 0) return NULL;
        if (copy) return PyErr_SetString(PyExc_BufferError, "the output exports in place, never as a copy"), NULL;
    }
    if (device_object && device_object != Py_None) {
        long requested_type = 0, requested_id = 0;
        if (integer_pair_from_object(device_object, "dl_device", &requested_type, &requested_id) != 0) return NULL;
        if (requested_type != (long)device.device_type || requested_id != (long)device.device_id)
            return PyErr_SetString(PyExc_BufferError, "the output exports only on the device it lives on"), NULL;
    }
    int versioned = 0;
    DLPackVersion version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    if (max_version_object && max_version_object != Py_None) {
        long major = 0, minor = 0;
        if (integer_pair_from_object(max_version_object, "max_version", &major, &minor) != 0) return NULL;
        versioned = major >= DLPACK_MAJOR_VERSION;
        // Every 1.x tensor shares this layout, so a consumer's older minor is stamped as asked.
        if (major == DLPACK_MAJOR_VERSION && minor >= 0 && minor < DLPACK_MINOR_VERSION)
            version.minor = (uint32_t)minor;
    }

    // The arena refuses every call while the tensor is alive, so no rewind reaches its memory.
    if (usearch_py_view_hold((PyObject*)self) != 0) return NULL;
    arena_buffer_dlpack_t* const export = PyMem_Calloc(1, sizeof(arena_buffer_dlpack_t));
    if (!export) {
        usearch_arena_release_outputs(usearch_py_arena_handle(self->arena));
        return PyErr_NoMemory();
    }
    export->owner = (ArenaBuffer*)Py_NewRef((PyObject*)self);
    export->consumer_stream = consumer_stream;
    for (int axis = 0; axis != self->rank; ++axis) {
        export->shape[axis] = self->shape[axis];
        export->strides[axis] = self->strides[axis] / self->item_bytes;
    }
    DLTensor* const tensor = versioned ? &export->managed.versioned.dl_tensor : &export->managed.legacy.dl_tensor;
    *tensor = (DLTensor) {
        .data = arena_buffer_address_on(self, device),
        .device = device,
        .ndim = self->rank,
        .dtype = arena_buffer_dlpack_type(self),
        .shape = export->shape,
        .strides = export->strides,
    };
    // Rows DLPack spells by their stored dtype travel at their logical width, not as bytes.
    if (self->rows.dtype == usearch_dtype_bf16_k || self->rows.dtype == usearch_dtype_e4m3_k ||
        self->rows.dtype == usearch_dtype_e5m2_k) {
        Py_ssize_t const unit_bytes = (Py_ssize_t)usearch_py_dtype_row_bytes(self->rows.dtype, 1);
        export->shape[self->rank - 1] = (int64_t)self->rows.columns;
        export->strides[0] = self->strides[0] / unit_bytes;
    }
    if (versioned) {
        export->managed.versioned.version = version;
        export->managed.versioned.manager_ctx = export;
        export->managed.versioned.deleter = arena_buffer_dlpack_versioned_deleter;
    }
    else {
        export->managed.legacy.manager_ctx = export;
        export->managed.legacy.deleter = arena_buffer_dlpack_legacy_deleter;
    }
    PyObject* const capsule = PyCapsule_New(&export->managed, versioned ? "dltensor_versioned" : "dltensor",
                                            arena_buffer_dlpack_capsule_free);
    if (!capsule) arena_buffer_dlpack_release(export);
    return capsule;
}

static PyObject* ArenaBuffer_dlpack_device(ArenaBuffer* self, PyObject* unused) {
    DLDevice device;
    if (arena_buffer_dlpack_device(self, &device) != 0) return NULL;
    return integer_pair_to_tuple((long)device.device_type, (long)device.device_id);
}

static PyMethodDef ArenaBuffer_methods[] = {
    {"__dlpack__", (PyCFunction)ArenaBuffer_dlpack, usearch_py_method_flags_k, doc_ArenaBuffer_dlpack},
    {"__dlpack_device__", (PyCFunction)ArenaBuffer_dlpack_device, METH_NOARGS,
     "The (device type, device ID) pair DLPack names where the output lives. Python-only."},
    {NULL, NULL, 0, NULL},
};

static void ArenaBuffer_dealloc(ArenaBuffer* self) {
    for (size_t reads = atomic_load(&self->cuda_array_interface_reads); reads; --reads)
        usearch_arena_release_outputs(usearch_py_arena_handle(self->arena));
    Py_XDECREF(self->arena);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static Py_ssize_t ArenaBuffer_length(ArenaBuffer* self) { return self->shape[0]; }

static PySequenceMethods ArenaBuffer_as_sequence = {.sq_length = (lenfunc)ArenaBuffer_length};

static PyBufferProcs ArenaBuffer_as_buffer = {.bf_getbuffer = (getbufferproc)ArenaBuffer_getbuffer,
                                              .bf_releasebuffer = (releasebufferproc)ArenaBuffer_releasebuffer};

static PyGetSetDef ArenaBuffer_getset[] = {
    {"__cuda_array_interface__", (getter)ArenaBuffer_get_cuda_array_interface, NULL,
     "Version 3 of the CUDA Array Interface, present only over device memory. Python-only.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

PyTypeObject ArenaBufferType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.ArenaBuffer",
    .tp_doc = "One output a call left in an Arena, exported zero-copy.",
    .tp_basicsize = sizeof(ArenaBuffer),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = NULL, // Behind the results a verb returns, never constructed by name.
    .tp_dealloc = (destructor)ArenaBuffer_dealloc,
    .tp_as_sequence = &ArenaBuffer_as_sequence,
    .tp_as_buffer = &ArenaBuffer_as_buffer,
    .tp_methods = ArenaBuffer_methods,
    .tp_getset = ArenaBuffer_getset,
};

/** Exports a result over its arena: these three answer the Arrow PyCapsule protocol for every type
 *  listing them, and each export holds the arena until the last consumer's release. */
static PyObject* ArenaOutput_arrow_c_array(PyObject* self, PyObject* const* args, Py_ssize_t positional_args_count,
                                           PyObject* args_names_tuple);
static PyObject* ArenaOutput_arrow_c_device_array(PyObject* self, PyObject* const* args,
                                                  Py_ssize_t positional_args_count, PyObject* args_names_tuple);
static PyObject* ArenaOutput_arrow_c_stream(PyObject* self, PyObject* const* args, Py_ssize_t positional_args_count,
                                            PyObject* args_names_tuple);

static char const doc_ArenaOutput_arrow_c_array[] = "Exports host rows as an Arrow schema and array capsule.";
static char const doc_ArenaOutput_arrow_c_device_array[] =
    "Exports rows as an Arrow schema and device array capsule, page-locked ones as the CPU's.";
static char const doc_ArenaOutput_arrow_c_stream[] = "Exports host rows as an Arrow stream of one chunk.";

static PyMethodDef ArenaOutput_methods[] = {
    {"__arrow_c_array__", (PyCFunction)ArenaOutput_arrow_c_array, usearch_py_method_flags_k,
     doc_ArenaOutput_arrow_c_array},
    {"__arrow_c_device_array__", (PyCFunction)ArenaOutput_arrow_c_device_array, usearch_py_method_flags_k,
     doc_ArenaOutput_arrow_c_device_array},
    {"__arrow_c_stream__", (PyCFunction)ArenaOutput_arrow_c_stream, usearch_py_method_flags_k,
     doc_ArenaOutput_arrow_c_stream},
    {NULL, NULL, 0, NULL},
};

static char const doc_DenseVectors[] =                                                        //
    "DenseVectors\n"                                                                          //
    "\n"                                                                                      //
    "The rows `get` wrote into an `Arena`, viewing it until it rewinds.\n"                    //
    "\n"                                                                                      //
    "A (count, dimensions) matrix for the kinds a buffer can format, and a (count,\n"         //
    "row_bytes) run of 'B' for the rest. Host rows export the writable buffer protocol;\n"    //
    "device rows export `__cuda_array_interface__` instead. Both export Arrow's fixed-size\n" //
    "list, or its fixed-size binary for `u1x8`, through the PyCapsule protocol.";

PyTypeObject DenseVectorsType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.DenseVectors",
    .tp_doc = doc_DenseVectors,
    .tp_basicsize = sizeof(ArenaBuffer),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_base = &ArenaBufferType,
    .tp_methods = ArenaOutput_methods,
};

static char const doc_Monolith[] =                                                         //
    "Monolith\n"                                                                           //
    "\n"                                                                                   //
    "The bytes `save_buffer` wrote into an `Arena`, viewing it until it rewinds: one\n"    //
    "(length,) run of 'B'. Host bytes export the writable buffer protocol; device bytes\n" //
    "export `__cuda_array_interface__` instead.";

PyTypeObject MonolithType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.Monolith",
    .tp_doc = doc_Monolith,
    .tp_basicsize = sizeof(ArenaBuffer),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_base = &ArenaBufferType,
};

/** Lays @p data out as a C-contiguous run of @p rank extents in @p shape for every protocol. */
static void arena_buffer_lay(ArenaBuffer* buffer, void const* data, Py_ssize_t const* shape, int rank) {
    buffer->data = data ? data : empty_output_k;
    buffer->rank = rank;
    Py_ssize_t stride = buffer->item_bytes;
    for (int axis = rank - 1; axis >= 0; --axis) {
        buffer->shape[axis] = shape[axis];
        buffer->strides[axis] = stride;
        stride *= shape[axis];
    }
}

PyObject* usearch_py_arena_buffer(PyTypeObject* type, PyObject* arena, uint64_t generation, void const* data,
                                  char const* format, Py_ssize_t item_bytes, Py_ssize_t const* shape, int rank) {
    ArenaBuffer* const exporter = (ArenaBuffer*)type->tp_alloc(type, 0);
    if (!exporter) return NULL;
    exporter->arena = Py_NewRef(arena);
    exporter->generation = generation;
    exporter->format = format;
    exporter->item_bytes = item_bytes;
    arena_buffer_lay(exporter, data, shape, rank);
    return (PyObject*)exporter;
}

/** Lays the @c count packed rows @p buffer holds out for export, in their format or as bytes. */
static void arena_buffer_lay_rows(ArenaBuffer* buffer) {
    usearch_rows_view_t const* const rows = &buffer->rows;
    char const* const format = usearch_py_dtype_buffer_format(rows->dtype);
    size_t const row_bytes = usearch_py_dtype_row_bytes(rows->dtype, rows->columns);
    Py_ssize_t const shape[2] = {(Py_ssize_t)buffer->count, format ? (Py_ssize_t)rows->columns : (Py_ssize_t)row_bytes};
    buffer->format = format ? format : "B";
    buffer->item_bytes = format ? (Py_ssize_t)usearch_py_dtype_row_bytes(rows->dtype, 1) : 1;
    arena_buffer_lay(buffer, rows->data, shape, 2);
}

PyObject* usearch_py_rows_new(PyObject* arena, uint64_t generation, usearch_rows_view_t const* rows, size_t count) {
    ArenaBuffer* const exporter = (ArenaBuffer*)DenseVectorsType.tp_alloc(&DenseVectorsType, 0);
    if (!exporter) return NULL;
    exporter->arena = Py_NewRef(arena);
    exporter->generation = generation;
    exporter->rows = *rows;
    exporter->count = count;
    arena_buffer_lay_rows(exporter);
    return (PyObject*)exporter;
}

PyObject* usearch_py_rows_answer(usearch_py_call_t* call) {
    arena_buffer_lay_rows((ArenaBuffer*)call->result);
    return Py_NewRef(call->result);
}

static char const doc_Matches[] =                                                              //
    "Matches\n"                                                                                //
    "\n"                                                                                       //
    "A ranked run `search` wrote into an `Arena`, viewing it until it rewinds.\n"              //
    "\n"                                                                                       //
    "Reads through to three outputs, so `np.asarray` costs nothing and NumPy is never\n"       //
    "required. No NumPy dtype expresses a 128-bit integer, so keys arrive as big-endian\n"     //
    "sixteen-byte rows. Each count bounds its own row, and the cells past it hold nothing a\n" //
    "call wrote.\n"                                                                            //
    "\n"                                                                                       //
    "Exports Arrow through the PyCapsule protocol as a LargeList of Struct<key, distance>,\n"  //
    "compacted into a copy that holds no arena; `distances` exports in place.\n"               //
    "\n"                                                                                       //
    "Attributes:\n"                                                                            //
    "  keys (buffer): Identities, `(queries, columns, 16)`, most significant byte first.\n"    //
    "  distances (DenseVectors): Distances, `(queries, columns)`, columns at most wanted.\n"   //
    "  counts (buffer): Match counts, `(queries,)`, each bounding its own row.\n"              //
    "\n"                                                                                       //
    "Example:\n"                                                                               //
    "  >>> from array import array\n"                                                          //
    "  >>> index = usearch.DenseIndex.init_ram(dimensions=2)\n"                                //
    "  >>> index.reserve(1)\n"                                                                 //
    "  >>> index.insert([5], array('d', [0.1, 0.2]))\n"                                        //
    "  >>> matches = index.search(array('d', [0.1, 0.2]), 3)\n"                                //
    "  >>> len(matches), int(matches[0][0].key)\n"                                             //
    "  (1, 5)";

PyObject* usearch_py_matches_new(PyObject* arena, uint64_t generation, usearch_matches_view_t const* view,
                                 size_t queries) {
    Matches* const matches = (Matches*)MatchesType.tp_alloc(&MatchesType, 0);
    if (!matches) return NULL;
    matches->arena = Py_NewRef(arena);
    matches->generation = generation;
    matches->view = *view;
    matches->queries = queries;
    return (PyObject*)matches;
}

static void Matches_dealloc(Matches* self) {
    Py_XDECREF(self->arena);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static Py_ssize_t Matches_length(Matches* self) { return (Py_ssize_t)self->queries; }

static PyObject* Matches_item(Matches* self, Py_ssize_t query_index) {
    // `PySequence_GetItem` normalizes a negative index before reaching here.
    if (query_index < 0 || (size_t)query_index >= self->queries) {
        PyErr_SetString(PyExc_IndexError, "query index out of range");
        return NULL;
    }
    if (usearch_py_view_hold_for_host((PyObject*)self) != 0) return NULL;
    usearch_matches_view_t const* const view = &self->view;
    // A count is the engine's word, and the sibling `multiply` verb documents counts that
    // exceed the column width outright - so it bounds a read here rather than defining one.
    size_t const found = view->counts[query_index] < view->columns ? view->counts[query_index] : view->columns;
    size_t const offset = (size_t)query_index * view->columns;
    PyObject* matches = PyTuple_New((Py_ssize_t)found);
    for (size_t match_index = 0; matches && match_index != found; ++match_index) {
        PyObject* const match = usearch_py_match_to_object(view->keys[offset + match_index],
                                                           view->scores[offset + match_index]);
        if (!match) Py_CLEAR(matches);
        else PyTuple_SET_ITEM(matches, (Py_ssize_t)match_index, match);
    }
    usearch_py_view_release((PyObject*)self);
    return matches;
}

static PyObject* Matches_repr(Matches* self) {
    return PyUnicode_FromFormat("Matches(queries=%zu, columns=%zu)", self->queries, self->view.columns);
}

static PyObject* Matches_get_keys(Matches* self, void* closure) {
    if (usearch_py_view_hold((PyObject*)self) != 0) return NULL;
    Py_ssize_t const shape[3] = {(Py_ssize_t)self->queries, (Py_ssize_t)self->view.columns,
                                 (Py_ssize_t)sizeof(usearch_key_t)};
    PyObject* const view = usearch_py_arena_buffer(&ArenaBufferType, self->arena, self->generation, self->view.keys,
                                                   "B", 1, shape, 3);
    usearch_py_view_release((PyObject*)self);
    return view;
}

static PyObject* Matches_get_distances(Matches* self, void* closure) {
    if (usearch_py_view_hold((PyObject*)self) != 0) return NULL;
    usearch_rows_view_t const distances = {.data = self->view.scores,
                                           .stride = self->view.columns * sizeof(usearch_distance_t),
                                           .columns = self->view.columns,
                                           .dtype = usearch_dtype_f64_k};
    PyObject* const view = usearch_py_rows_new(self->arena, self->generation, &distances, self->queries);
    usearch_py_view_release((PyObject*)self);
    return view;
}

static PyObject* Matches_get_counts(Matches* self, void* closure) {
    if (usearch_py_view_hold((PyObject*)self) != 0) return NULL;
    Py_ssize_t const shape[1] = {(Py_ssize_t)self->queries};
    PyObject* const view = usearch_py_arena_buffer(&ArenaBufferType, self->arena, self->generation, self->view.counts,
                                                   "N", sizeof(size_t), shape, 1);
    usearch_py_view_release((PyObject*)self);
    return view;
}

static PyGetSetDef Matches_getset[] = {
    {"keys", (getter)Matches_get_keys, NULL, "(queries, columns, 16) identities, most significant byte first.", NULL},
    {"distances", (getter)Matches_get_distances, NULL, "(queries, columns) distances, in the index's own metric.",
     NULL},
    {"counts", (getter)Matches_get_counts, NULL, "(queries,) match counts, each bounding its own row.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PySequenceMethods Matches_as_sequence = {
    .sq_length = (lenfunc)Matches_length,
    .sq_item = (ssizeargfunc)Matches_item,
};

PyTypeObject MatchesType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.Matches",
    .tp_doc = doc_Matches,
    .tp_basicsize = sizeof(Matches),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = NULL, // Returned by `search`, never constructed by name.
    .tp_dealloc = (destructor)Matches_dealloc,
    .tp_repr = (reprfunc)Matches_repr,
    .tp_as_sequence = &Matches_as_sequence,
    .tp_methods = ArenaOutput_methods,
    .tp_getset = Matches_getset,
};

static char const doc_DenseProducts[] =                                                           //
    "DenseProducts\n"                                                                             //
    "\n"                                                                                          //
    "The ragged sparse product `multiply` wrote into an `Arena`, viewing it until it rewinds:\n"  //
    "per left row, every pair its walk scored, in traversal order, ragged by Apache Arrow\n"      //
    "offsets.\n"                                                                                  //
    "\n"                                                                                          //
    "`offsets` is a (queries + 1,) run of unsigned words, left row `i` spanning pairs\n"          //
    "`offsets[i]` up to `offsets[i + 1]`. `keys`, a (pairs, 16) run naming each pair's indexed\n" //
    "entry, and `scores`, the (pairs,) float64 products, sit beside them. `required` counts\n"    //
    "the pairs scored before `wanted` cut any. `len()` counts the left rows, and `query(i)`\n"    //
    "answers the (keys, scores) of one. `maxsim` lands its documents alike, one run per\n"        //
    "query, largest first, its `required` counting the documents scored before `wanted`\n"        //
    "cut any.";

PyObject* usearch_py_products_new(PyObject* arena, uint64_t generation, usearch_matches_tape_view_t const* view,
                                  size_t queries, size_t pairs, size_t required) {
    DenseProducts* const products = (DenseProducts*)DenseProductsType.tp_alloc(&DenseProductsType, 0);
    if (!products) return NULL;
    products->arena = Py_NewRef(arena);
    products->generation = generation;
    products->view = *view;
    products->queries = queries;
    products->pairs = pairs;
    products->required = required;
    return (PyObject*)products;
}

static void DenseProducts_dealloc(DenseProducts* self) {
    Py_XDECREF(self->arena);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static Py_ssize_t DenseProducts_length(DenseProducts* self) { return (Py_ssize_t)self->queries; }

static PyObject* DenseProducts_get_offsets(DenseProducts* self, void* closure) {
    if (usearch_py_view_hold((PyObject*)self) != 0) return NULL;
    Py_ssize_t const shape[1] = {(Py_ssize_t)self->queries + 1};
    PyObject* const view = usearch_py_arena_buffer(&ArenaBufferType, self->arena, self->generation, self->view.offsets,
                                                   "N", sizeof(size_t), shape, 1);
    usearch_py_view_release((PyObject*)self);
    return view;
}

static PyObject* DenseProducts_get_keys(DenseProducts* self, void* closure) {
    if (usearch_py_view_hold((PyObject*)self) != 0) return NULL;
    Py_ssize_t const shape[2] = {(Py_ssize_t)self->pairs, (Py_ssize_t)sizeof(usearch_key_t)};
    PyObject* const view = usearch_py_arena_buffer(&ArenaBufferType, self->arena, self->generation, self->view.keys,
                                                   "B", 1, shape, 2);
    usearch_py_view_release((PyObject*)self);
    return view;
}

static PyObject* DenseProducts_get_scores(DenseProducts* self, void* closure) {
    if (usearch_py_view_hold((PyObject*)self) != 0) return NULL;
    Py_ssize_t const shape[1] = {(Py_ssize_t)self->pairs};
    PyObject* const view = usearch_py_arena_buffer(&ArenaBufferType, self->arena, self->generation, self->view.scores,
                                                   "d", sizeof(usearch_distance_t), shape, 1);
    usearch_py_view_release((PyObject*)self);
    return view;
}

static PyObject* DenseProducts_get_required(DenseProducts* self, void* closure) {
    return PyLong_FromSize_t(self->required);
}

static PyObject* DenseProducts_query(DenseProducts* self, PyObject* query_object) {
    Py_ssize_t const query = PyNumber_AsSsize_t(query_object, PyExc_IndexError);
    if (query == -1 && PyErr_Occurred()) return NULL;
    if (query < 0 || (size_t)query >= self->queries) {
        PyErr_SetString(PyExc_IndexError, "query index out of range");
        return NULL;
    }
    if (usearch_py_view_hold_for_host((PyObject*)self) != 0) return NULL;
    size_t const begin = self->view.offsets[query], end = self->view.offsets[query + 1];
    usearch_py_view_release((PyObject*)self);
    Py_ssize_t const keys_shape[2] = {(Py_ssize_t)(end - begin), (Py_ssize_t)sizeof(usearch_key_t)};
    Py_ssize_t const scores_shape[1] = {(Py_ssize_t)(end - begin)};
    PyObject* const keys = usearch_py_arena_buffer(&ArenaBufferType, self->arena, self->generation,
                                                   self->view.keys + begin, "B", 1, keys_shape, 2);
    PyObject* const scores = keys ? usearch_py_arena_buffer(&ArenaBufferType, self->arena, self->generation,
                                                            self->view.scores + begin, "d", sizeof(usearch_distance_t),
                                                            scores_shape, 1)
                                  : NULL;
    PyObject* const pair = scores ? PyTuple_Pack(2, keys, scores) : NULL;
    Py_XDECREF(scores);
    Py_XDECREF(keys);
    return pair;
}

static PyObject* DenseProducts_repr(DenseProducts* self) {
    return PyUnicode_FromFormat("DenseProducts(queries=%zu, required=%zu)", self->queries, self->required);
}

static PyMethodDef DenseProducts_methods[] = {
    {"query", (PyCFunction)DenseProducts_query, METH_O,
     "The (keys, scores) of left row or query `i`, using the arena. Python-only."},
    {"__arrow_c_array__", (PyCFunction)ArenaOutput_arrow_c_array, usearch_py_method_flags_k,
     doc_ArenaOutput_arrow_c_array},
    {"__arrow_c_device_array__", (PyCFunction)ArenaOutput_arrow_c_device_array, usearch_py_method_flags_k,
     doc_ArenaOutput_arrow_c_device_array},
    {"__arrow_c_stream__", (PyCFunction)ArenaOutput_arrow_c_stream, usearch_py_method_flags_k,
     doc_ArenaOutput_arrow_c_stream},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef DenseProducts_getset[] = {
    {"offsets", (getter)DenseProducts_get_offsets, NULL, "(queries + 1,) Apache Arrow offsets.", NULL},
    {"keys", (getter)DenseProducts_get_keys, NULL, "(pairs, 16) identities of the indexed entries.", NULL},
    {"scores", (getter)DenseProducts_get_scores, NULL, "(pairs,) float64 products.", NULL},
    {"required", (getter)DenseProducts_get_required, NULL, "Pairs scored before the bound cut any.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PySequenceMethods DenseProducts_as_sequence = {.sq_length = (lenfunc)DenseProducts_length};

PyTypeObject DenseProductsType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.DenseProducts",
    .tp_doc = doc_DenseProducts,
    .tp_basicsize = sizeof(DenseProducts),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = NULL, // Returned by `multiply` and `maxsim`, never constructed by name.
    .tp_dealloc = (destructor)DenseProducts_dealloc,
    .tp_repr = (reprfunc)DenseProducts_repr,
    .tp_as_sequence = &DenseProducts_as_sequence,
    .tp_methods = DenseProducts_methods,
    .tp_getset = DenseProducts_getset,
};

#pragma endregion Arena Buffers

#pragma region Arrow Outputs

/** Runs on whichever thread the last consumer lets go on, so it takes the interpreter itself. */
static void arrow_hold_release(struct ArrowArray* array) {
    arrow_hold_t* const hold = (arrow_hold_t*)array->private_data;
    array->private_data = hold->private_data;
    array->release = hold->release;
    array->release(array);
    PyGILState_STATE const interpreter = PyGILState_Ensure();
    Py_DECREF(hold->arena);
    PyGILState_Release(interpreter);
    PyMem_RawFree(hold);
}

/** Has @p array and every node under it hold @p arena until its own release; answers 0, or -1 out
 *  of memory, where each node still releases what it holds. */
static int arrow_hold_nodes(struct ArrowArray* array, PyObject* arena) {
    arrow_hold_t* const hold = (arrow_hold_t*)PyMem_RawMalloc(sizeof(arrow_hold_t));
    if (!hold) return -1;
    hold->release = array->release;
    hold->private_data = array->private_data;
    hold->arena = Py_NewRef(arena);
    array->release = arrow_hold_release;
    array->private_data = hold;
    for (int64_t child = 0; child != array->n_children; ++child)
        if (arrow_hold_nodes(array->children[child], arena) != 0) return -1;
    return 0;
}

/** Exports @p self through the library's converter of its type. */
static usearch_status_t arena_output_to_arrow(PyObject* self, usearch_arena_t arena, struct ArrowSchema* schema,
                                              struct ArrowDeviceArray* device_array) {
    if (PyObject_TypeCheck(self, &DenseProductsType)) {
        DenseProducts const* const products = (DenseProducts const*)self;
        return usearch_matches_tape_view_to_arrow(products->view, products->queries, arena, schema, device_array);
    }
    ArenaBuffer const* const buffer = (ArenaBuffer const*)self;
    usearch_rows_view_t const rows = {.data = buffer->data,
                                      .stride = (size_t)buffer->strides[0],
                                      .columns = buffer->rows.columns,
                                      .dtype = buffer->rows.dtype};
    return usearch_rows_view_to_arrow(rows, (size_t)buffer->shape[0], arena, schema, device_array);
}

/** Exports @p self into @p schema and @p device_array in place, holding its arena, which leads
 *  every result as it leads an @c ArenaBuffer, until the last node of @p device_array is released.
 *  Page-locked memory goes out as the CPU's, as PyArrow refuses its own device types. Answers 0, or
 *  -1 with a Python exception set. */
static int arena_output_export(PyObject* self, struct ArrowSchema* schema, struct ArrowDeviceArray* device_array) {
    PyObject* const arena = ((ArenaBuffer const*)self)->arena;
    usearch_status_t const status = arena_output_to_arrow(self, usearch_py_arena_handle(arena), schema, device_array);
    if (status != usearch_status_success_k) return usearch_py_raise(status, "exporting the output as Arrow failed");
    if (arrow_host_readable(device_array->device_type))
        device_array->device_type = ARROW_DEVICE_CPU, device_array->device_id = -1;
    if (arrow_hold_nodes(&device_array->array, arena) == 0) return 0;
    device_array->array.release(&device_array->array);
    schema->release(schema);
    PyErr_NoMemory();
    return -1;
}

/** The nodes of a compacted export and the columns behind them, one block freed with the last node
 *  standing, as a consumer may move children out and release them in any order. */
typedef struct arrow_compacted_t {
    atomic_size_t live;
    struct ArrowArray nodes[3];
    struct ArrowArray* children[3];
    void const* buffers[4][2];
} arrow_compacted_t;

static void arrow_compacted_release(struct ArrowArray* array) {
    arrow_compacted_t* const block = (arrow_compacted_t*)array->private_data;
    for (int64_t child = 0; child != array->n_children; ++child)
        if (array->children[child]->release) array->children[child]->release(array->children[child]);
    array->release = NULL;
    if (atomic_fetch_sub_explicit(&block->live, 1, memory_order_acq_rel) == 1) PyMem_RawFree(block);
}

static void arrow_compacted_schema_release(struct ArrowSchema* schema) {
    arrow_compacted_schema_t* const block = (arrow_compacted_schema_t*)schema->private_data;
    if (block->match.release) block->match.release(&block->match);
    schema->release = NULL;
    PyMem_RawFree(block);
}

/** One node of a compacted export over @p buffers_count entries of @p buffers. */
static struct ArrowArray arrow_compacted_node(arrow_compacted_t* block, int64_t length, void const** buffers,
                                              int64_t buffers_count, struct ArrowArray** children,
                                              int64_t children_count) {
    struct ArrowArray const node = {.length = length,
                                    .n_buffers = buffers_count,
                                    .n_children = children_count,
                                    .buffers = buffers,
                                    .children = children,
                                    .release = arrow_compacted_release,
                                    .private_data = block};
    return node;
}

/**
 *  @brief Exports a copy of @p self as a LargeList of @c Struct<key,distance>, each query's matches
 *      end to end, which holds no arena; 0, or -1 with an exception set.
 *
 *  The child schema moves out of an export of no rows, so its tags stay the library's.
 */
static int matches_compact_export(Matches* self, struct ArrowSchema* schema, struct ArrowDeviceArray* device_array) {
    if (usearch_py_refuse_host_read(self->arena) != 0) return -1;
    usearch_matches_tape_view_t const nothing = {0};
    struct ArrowSchema view_schema;
    struct ArrowDeviceArray view_array;
    usearch_status_t const status = usearch_matches_tape_view_to_arrow(nothing, 0, usearch_py_arena_handle(self->arena),
                                                                       &view_schema, &view_array);
    if (status != usearch_status_success_k) return usearch_py_raise(status, "exporting the matches failed");
    view_array.array.release(&view_array.array);
    arrow_compacted_schema_t* const root = (arrow_compacted_schema_t*)PyMem_RawMalloc(sizeof(arrow_compacted_schema_t));
    if (!root) {
        view_schema.release(&view_schema);
        PyErr_NoMemory();
        return -1;
    }
    root->match = *view_schema.children[0];
    view_schema.children[0]->release = NULL;
    view_schema.release(&view_schema);
    root->children[0] = &root->match;
    struct ArrowSchema const list = {.format = "+L",
                                     .name = "",
                                     .n_children = 1,
                                     .children = root->children,
                                     .release = arrow_compacted_schema_release,
                                     .private_data = root};

    size_t const* const counts = self->view.counts;
    size_t const columns = self->view.columns;
    size_t total = 0;
    for (size_t query = 0; query != self->queries; ++query) total += counts[query] < columns ? counts[query] : columns;
    size_t const offsets_bytes = (self->queries + 1) * sizeof(int64_t);
    size_t const bytes = sizeof(arrow_compacted_t) + offsets_bytes + total * (sizeof(usearch_key_t) + sizeof(double));
    arrow_compacted_t* const block = (arrow_compacted_t*)PyMem_RawMalloc(bytes);
    if (!block) {
        arrow_compacted_schema_release(&(struct ArrowSchema) {.private_data = root});
        PyErr_NoMemory();
        return -1;
    }
    int64_t* const offsets = (int64_t*)(block + 1);
    char* const key_bytes = (char*)(offsets + self->queries + 1);
    char* const distance_bytes = key_bytes + total * sizeof(usearch_key_t);
    size_t written = 0;
    offsets[0] = 0;
    for (size_t query = 0; query != self->queries; ++query) {
        size_t const found = counts[query] < columns ? counts[query] : columns;
        size_t const first = query * columns;
        if (found) {
            memcpy(key_bytes + written * sizeof(usearch_key_t), self->view.keys + first, found * sizeof(usearch_key_t));
            memcpy(distance_bytes + written * sizeof(double), self->view.scores + first, found * sizeof(double));
        }
        written += found;
        offsets[query + 1] = (int64_t)written;
    }

    atomic_init(&block->live, 4);
    block->buffers[0][0] = block->buffers[1][0] = block->buffers[2][0] = block->buffers[3][0] = NULL;
    block->buffers[0][1] = offsets;
    block->buffers[2][1] = key_bytes;
    block->buffers[3][1] = distance_bytes;
    for (size_t node = 0; node != 3; ++node) block->children[node] = &block->nodes[node];
    block->nodes[0] = arrow_compacted_node(block, (int64_t)total, block->buffers[1], 1, &block->children[1], 2);
    block->nodes[1] = arrow_compacted_node(block, (int64_t)total, block->buffers[2], 2, NULL, 0);
    block->nodes[2] = arrow_compacted_node(block, (int64_t)total, block->buffers[3], 2, NULL, 0);
    memset(device_array, 0, sizeof(*device_array));
    device_array->array = arrow_compacted_node(block, (int64_t)self->queries, block->buffers[0], 2, &block->children[0],
                                               1);
    device_array->device_id = -1;
    device_array->device_type = ARROW_DEVICE_CPU;
    *schema = list;
    return 0;
}

/** Exports @p self into a schema and an array, a @c Matches compacted, as no padded run exports in
 *  place. */
static int arena_output_export_as(PyObject* self, struct ArrowSchema* schema, struct ArrowDeviceArray* device_array) {
    // Held while the compaction copies or the library counts its export, so no call rewinds
    if (usearch_py_view_hold(self) != 0) return -1;
    int const exported = PyObject_TypeCheck(self, &MatchesType)
                             ? matches_compact_export((Matches*)self, schema, device_array)
                             : arena_output_export(self, schema, device_array);
    usearch_py_view_release(self);
    return exported;
}

/** Binds the one optional argument the protocol's methods take, leaving any request to its
 *  consumer to cast. */
static int arena_output_requested(char const* verb, PyObject* const* args, Py_ssize_t positional_args_count,
                                  PyObject* args_names_tuple) {
    PyObject* requested = NULL;
    usearch_py_argument_t const arguments[] = {{"requested_schema", &requested}};
    return usearch_py_arguments_parse(verb, args, positional_args_count, args_names_tuple, 0, 1, arguments,
                                      usearch_py_table_size_(arguments));
}

static void arrow_schema_capsule_free(PyObject* capsule) {
    struct ArrowSchema* const schema = (struct ArrowSchema*)PyCapsule_GetPointer(capsule, "arrow_schema");
    if (schema->release) schema->release(schema);
    PyMem_Free(schema);
}

static void arrow_array_capsule_free(PyObject* capsule) {
    struct ArrowArray* const array = (struct ArrowArray*)PyCapsule_GetPointer(capsule, "arrow_array");
    if (array->release) array->release(array);
    PyMem_Free(array);
}

static void arrow_device_array_capsule_free(PyObject* capsule) {
    struct ArrowDeviceArray* const device_array = (struct ArrowDeviceArray*)PyCapsule_GetPointer(capsule,
                                                                                                 "arrow_device_array");
    if (device_array->array.release) device_array->array.release(&device_array->array);
    PyMem_Free(device_array);
}

/** A new capsule owning @p block under @p name, or NULL, freeing it, with an exception set. */
static PyObject* arrow_capsule(void* block, char const* name, PyCapsule_Destructor destructor) {
    PyObject* const capsule = PyCapsule_New(block, name, destructor);
    if (!capsule) PyMem_Free(block);
    return capsule;
}

/** Pairs a schema capsule moved out of @p schema with @p array, taking the array capsule; a new
 *  tuple, or NULL with an exception set and every export released. */
static PyObject* arrow_capsules_pair(struct ArrowSchema* schema, PyObject* array) {
    struct ArrowSchema* const owned = (struct ArrowSchema*)PyMem_Malloc(sizeof(*owned));
    if (!owned) {
        schema->release(schema);
        Py_DECREF(array);
        return PyErr_NoMemory();
    }
    *owned = *schema;
    schema->release = NULL;
    PyObject* const capsule = PyCapsule_New(owned, "arrow_schema", arrow_schema_capsule_free);
    if (!capsule) owned->release(owned), PyMem_Free(owned);
    PyObject* const pair = capsule ? PyTuple_Pack(2, capsule, array) : NULL;
    Py_XDECREF(capsule);
    Py_DECREF(array);
    return pair;
}

/** Refuses device memory, which a host array cannot name; 0, or -1 with the export released. */
static int arrow_host_only(struct ArrowSchema* schema, struct ArrowDeviceArray* device_array) {
    if (arrow_host_readable(device_array->device_type)) return 0;
    device_array->array.release(&device_array->array);
    schema->release(schema);
    return usearch_py_raise(usearch_status_device_k,
                            "the output lives in device memory; read `__arrow_c_device_array__`");
}

static PyObject* ArenaOutput_arrow_c_array(PyObject* self, PyObject* const* args, Py_ssize_t positional_args_count,
                                           PyObject* args_names_tuple) {
    if (arena_output_requested("__arrow_c_array__", args, positional_args_count, args_names_tuple) != 0) return NULL;
    struct ArrowSchema schema;
    struct ArrowDeviceArray device_array;
    if (arena_output_export_as(self, &schema, &device_array) != 0 || arrow_host_only(&schema, &device_array) != 0)
        return NULL;
    struct ArrowArray* const owned = (struct ArrowArray*)PyMem_Malloc(sizeof(*owned));
    if (!owned) {
        device_array.array.release(&device_array.array);
        schema.release(&schema);
        return PyErr_NoMemory();
    }
    *owned = device_array.array;
    PyObject* const capsule = arrow_capsule(owned, "arrow_array", arrow_array_capsule_free);
    if (!capsule) {
        // Freeing the capsule's block left the array to release here.
        device_array.array.release(&device_array.array);
        schema.release(&schema);
        return NULL;
    }
    return arrow_capsules_pair(&schema, capsule);
}

static PyObject* ArenaOutput_arrow_c_device_array(PyObject* self, PyObject* const* args,
                                                  Py_ssize_t positional_args_count, PyObject* args_names_tuple) {
    if (arena_output_requested("__arrow_c_device_array__", args, positional_args_count, args_names_tuple) != 0)
        return NULL;
    struct ArrowSchema schema;
    struct ArrowDeviceArray device_array;
    if (arena_output_export_as(self, &schema, &device_array) != 0) return NULL;
    struct ArrowDeviceArray* const owned = (struct ArrowDeviceArray*)PyMem_Malloc(sizeof(*owned));
    if (!owned) {
        device_array.array.release(&device_array.array);
        schema.release(&schema);
        return PyErr_NoMemory();
    }
    *owned = device_array;
    PyObject* const capsule = arrow_capsule(owned, "arrow_device_array", arrow_device_array_capsule_free);
    if (!capsule) {
        device_array.array.release(&device_array.array);
        schema.release(&schema);
        return NULL;
    }
    return arrow_capsules_pair(&schema, capsule);
}

/** Exports the stream's output with the interpreter taken, a failure read back as @c EIO. */
static int arrow_stream_export(arrow_stream_state_t* state, struct ArrowSchema* schema,
                               struct ArrowDeviceArray* device_array) {
    PyGILState_STATE const interpreter = PyGILState_Ensure();
    int status = arena_output_export_as(state->output, schema, device_array);
    if (status == 0) status = arrow_host_only(schema, device_array);
    if (status != 0) PyErr_Clear();
    PyGILState_Release(interpreter);
    return status != 0 ? EIO : 0;
}

static int arrow_stream_get_schema(struct ArrowArrayStream* stream, struct ArrowSchema* out) {
    struct ArrowDeviceArray device_array;
    int const status = arrow_stream_export((arrow_stream_state_t*)stream->private_data, out, &device_array);
    if (!status) device_array.array.release(&device_array.array);
    return status;
}

static int arrow_stream_get_next(struct ArrowArrayStream* stream, struct ArrowArray* out) {
    arrow_stream_state_t* const state = (arrow_stream_state_t*)stream->private_data;
    memset(out, 0, sizeof(*out));
    if (state->finished) return 0;
    struct ArrowSchema schema;
    struct ArrowDeviceArray device_array;
    int const status = arrow_stream_export(state, &schema, &device_array);
    if (status) return status;
    schema.release(&schema);
    *out = device_array.array;
    state->finished = 1;
    return 0;
}

static char const* arrow_stream_get_last_error(struct ArrowArrayStream* stream) {
    return "the output lives in device memory";
}

static void arrow_stream_release(struct ArrowArrayStream* stream) {
    arrow_stream_state_t* const state = (arrow_stream_state_t*)stream->private_data;
    PyGILState_STATE const interpreter = PyGILState_Ensure();
    Py_DECREF(state->output);
    PyGILState_Release(interpreter);
    PyMem_RawFree(state);
    stream->release = NULL;
}

static void arrow_stream_capsule_free(PyObject* capsule) {
    struct ArrowArrayStream* const stream = (struct ArrowArrayStream*)PyCapsule_GetPointer(capsule,
                                                                                           "arrow_array_stream");
    if (stream->release) stream->release(stream);
    PyMem_Free(stream);
}

static PyObject* ArenaOutput_arrow_c_stream(PyObject* self, PyObject* const* args, Py_ssize_t positional_args_count,
                                            PyObject* args_names_tuple) {
    if (arena_output_requested("__arrow_c_stream__", args, positional_args_count, args_names_tuple) != 0) return NULL;
    arrow_stream_state_t* const state = (arrow_stream_state_t*)PyMem_RawMalloc(sizeof(*state));
    struct ArrowArrayStream* const stream = (struct ArrowArrayStream*)PyMem_Malloc(sizeof(*stream));
    if (!state || !stream) {
        PyMem_RawFree(state);
        PyMem_Free(stream);
        return PyErr_NoMemory();
    }
    state->output = Py_NewRef(self);
    state->finished = 0;
    stream->get_schema = arrow_stream_get_schema;
    stream->get_next = arrow_stream_get_next;
    stream->get_last_error = arrow_stream_get_last_error;
    stream->release = arrow_stream_release;
    stream->private_data = state;
    PyObject* const capsule = PyCapsule_New(stream, "arrow_array_stream", arrow_stream_capsule_free);
    if (!capsule) {
        arrow_stream_release(stream);
        PyMem_Free(stream);
    }
    return capsule;
}

#pragma endregion Arrow Outputs

#pragma region Arenas

static char const doc_Arena[] =                                                                 //
    "Arena() or Arena(executor, /, *, residency)\n"                                             //
    "\n"                                                                                        //
    "The memory every output whose length scales with a call lands in - matches, rows,\n"       //
    "products, monoliths - and each call handed it rewinds, so a steady loop allocates once.\n" //
    "A verb given none makes a fresh one in RAM its result owns; passing one reuses it.\n"      //
    "\n"                                                                                        //
    "An arena of an executor names its `residency`: `Residency.RAM` makes host pages,\n"        //
    "page-locked for a GPU executor, whose calls copy their outputs into them before they\n"    //
    "are final, so NumPy reads them in place, and `Residency.VRAM` leaves them in the memory\n" //
    "of its GPU. A GPU arena serves its executor's calls alone. Results are zero-copy views\n"  //
    "over it until the next call handed it rewinds it, after which reading one raises\n"        //
    "`ValueError`, so a result to keep is copied first. While a view of a result is exported\n" //
    "- a `memoryview` or NumPy array, a DLPack tensor, an Arrow array, a read\n"                //
    "`__cuda_array_interface__` - a call naming it and `close` raise `ContendedError`, a\n"     //
    "`BufferError`, as does one naming it while another writes it. `residency` says where\n"    //
    "results live. It holds the executor that made it, whose threads live as long as the\n"     //
    "arena; a GPU arena serves only that executor's calls, any other or none raising\n"         //
    "`DeviceError`.\n"                                                                          //
    "Calls `usearch_arena_init`.\n"                                                             //
    "\n"                                                                                        //
    "Args:\n"                                                                                   //
    "  executor (Executor): The executor whose calls it serves; without one, the arena is\n"    //
    "    host pages for the calling thread.\n"                                                  //
    "  residency (Residency): Where the outputs land, which every executor needs named;\n"      //
    "    `Residency.VRAM` needs a GPU executor.\n"                                              //
    "\n"                                                                                        //
    "Example:\n"                                                                                //
    "  >>> from array import array\n"                                                           //
    "  >>> index = usearch.DenseIndex.init_ram(dimensions=2)\n"                                 //
    "  >>> index.reserve(2)\n"                                                                  //
    "  >>> index.insert([1], array('d', [0.1, 0.2]))\n"                                         //
    "  >>> index.insert([2], array('d', [0.3, 0.4]))\n"                                         //
    "  >>> arena = usearch.Arena()\n"                                                           //
    "  >>> first = bytes(index.get(1, arena))\n"                                                //
    "  >>> memoryview(index.get(2, arena)).shape\n"                                             //
    "  (1, 2)";

/** A new @c Arena on the @p residency side of the @c Executor @p executor_object, holding it, or
 *  host pages for the calling thread under None; NULL with an exception set. */
static PyObject* arena_new(PyObject* executor_object, usearch_residency_t residency) {
    usearch_executor_t executor = NULL;
    if (executor_object != Py_None && usearch_py_executor_from_object(executor_object, &executor) != 0) return NULL;

    usearch_arena_t handle = NULL;
    usearch_outcome_t outcome = {0};
    usearch_arena_init_t arguments = {.arena = &handle,
                                      .executor = executor,
                                      .residency = residency,
                                      .outcome = &outcome};
    usearch_arena_init(&arguments);
    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    Arena* const arena = (Arena*)ArenaType.tp_alloc(&ArenaType, 0);
    if (!arena) {
        usearch_arena_free(handle);
        return NULL;
    }
    arena->handle = handle;
    // Its memory is the executor's to place and free, so the executor lives while it does.
    if (executor) arena->executor = (Executor*)Py_NewRef(executor_object);
    if (usearch_executor_residency(executor) == usearch_residency_vram_k)
        atomic_init(&arena->vram_executor, arena->executor);
    return (PyObject*)arena;
}

static PyObject* Arena_tp_new(PyTypeObject* type, PyObject* args, PyObject* keywords) {
    Py_ssize_t const positional_args_count = PyTuple_GET_SIZE(args);
    PyObject* const residency_object = keywords ? PyDict_GetItemString(keywords, "residency") : NULL;
    if (positional_args_count > 1 || (keywords && PyDict_GET_SIZE(keywords) != (residency_object != NULL))) {
        PyErr_SetString(PyExc_TypeError, "Arena() takes nothing, or an executor and its residency");
        return NULL;
    }
    int residency = usearch_residency_unknown_k;
    if (usearch_py_class_from_object(residency_object, "residency", &usearch_py_residency, &residency) != 0)
        return NULL;
    return arena_new(positional_args_count ? PyTuple_GET_ITEM(args, 0) : Py_None, (usearch_residency_t)residency);
}

/** Follows every export on the @c unfollowed stack of @p arena and releases its hold, answering the
 *  first failed follow's status with that export and the rest pushed back. */
static usearch_status_t arena_follow_unfollowed(Arena* arena) {
    arena_buffer_dlpack_t* exported = atomic_exchange(&arena->unfollowed, NULL);
    while (exported) {
        usearch_status_t const followed = arena_follow(arena, exported->consumer_stream);
        if (followed != usearch_status_success_k) {
            arena_buffer_dlpack_t* last = exported;
            while (last->next) last = last->next;
            arena_push_unfollowed(arena, exported, last);
            return followed;
        }
        arena_buffer_dlpack_t* const next = exported->next;
        usearch_arena_release_outputs(arena->handle);
        PyMem_Free(exported);
        exported = next;
    }
    return usearch_status_success_k;
}

/** Reports a failed @p status of an arena being freed, which has no caller to raise it to. */
static void arena_report_freed(usearch_status_t status, char const* message) {
    if (status == usearch_status_success_k) return;
    PyObject* const pending = PyErr_GetRaisedException();
    usearch_py_raise(status, message);
    PyErr_WriteUnraisable(NULL);
    PyErr_SetRaisedException(pending);
}

static void Arena_dealloc(Arena* self) {
    usearch_status_t followed = arena_follow_unfollowed(self);
    if (followed != usearch_status_success_k) {
        // A busy executor follows no stream, so it finishes its calls first
        usearch_outcome_t outcome = {0};
        usearch_executor_drain_t drain = {.executor = self->executor ? self->executor->handle : NULL,
                                          .outcome = &outcome,
                                          .mood = usearch_mood_parked_k};
        Py_BEGIN_ALLOW_THREADS;
        if (drain.executor) usearch_executor_drain(&drain);
        Py_END_ALLOW_THREADS;
        followed = arena_follow_unfollowed(self);
    }
    usearch_outcome_t outcome = {.status = usearch_status_contended_k};
    usearch_arena_close_t arguments = {.arena = self->handle, .outcome = &outcome};
    Py_BEGIN_ALLOW_THREADS;
    if (followed == usearch_status_success_k) usearch_arena_close(&arguments);
    // A consumer may still read outputs it holds, whose free needs the executor: both stay
    if (outcome.status != usearch_status_contended_k) usearch_arena_free(self->handle);
    Py_END_ALLOW_THREADS;
    if (outcome.status == usearch_status_contended_k)
        arena_report_freed(followed == usearch_status_success_k ? outcome.status : followed,
                           "the arena stays allocated, as its outputs are still held");
    else {
        arena_report_freed(outcome.status, "the arena's memory could not be freed and stays allocated");
        Py_XDECREF((PyObject*)self->executor);
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static char const doc_Arena_close[] =                                                               //
    "close() -> None\n"                                                                             //
    "\n"                                                                                            //
    "Refuses every later call naming the arena, waits out the calls writing it, and frees its\n"    //
    "memory, so reading an earlier result raises `UninitializedError`; closing twice is safe.\n"    //
    "Raises `ContendedError`, also a `BufferError`, while a NumPy view, `memoryview` or DLPack\n"   //
    "export of its outputs is alive, and leaves the arena open then. It stays open too if its\n"    //
    "stream could not wait for a dropped export's consumer, raising why, as `UninitializedError`\n" //
    "once its executor closed. Raises `DeviceError`, the arena closed all the same, if\n"           //
    "page-locked memory could not be freed. Leaving a `with` block closes it. Calls\n"              //
    "`usearch_arena_close`.";

static PyObject* Arena_close(Arena* self, PyObject* unused) {
    // Dropped exports still held wait for their consumers' kernels, which may still read them
    usearch_status_t const followed = arena_follow_unfollowed(self);
    if (followed != usearch_status_success_k)
        return usearch_py_raise(followed, "the arena's stream could not wait for a dropped export's consumer"), NULL;
    usearch_outcome_t outcome = {0};
    usearch_arena_close_t arguments = {.arena = self->handle, .outcome = &outcome};
    // The close waits for calls whose callbacks may need the GIL
    Py_BEGIN_ALLOW_THREADS;
    usearch_arena_close(&arguments);
    Py_END_ALLOW_THREADS;
    if (outcome.status != usearch_status_contended_k) atomic_store(&self->vram_executor, NULL);
    if (usearch_py_raise_on_outcome(&outcome) != 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject* Arena_enter(PyObject* self, PyObject* unused) { return Py_NewRef(self); }

static PyObject* Arena_exit(PyObject* self, PyObject* const* args, Py_ssize_t count) {
    return Arena_close((Arena*)self, NULL);
}

static PyObject* Arena_get_residency(Arena* self, void* closure) {
    return usearch_py_enum_to_object(&usearch_py_residency, usearch_arena_residency(self->handle));
}

static PyGetSetDef Arena_getset[] = {
    {"residency", (getter)Arena_get_residency, NULL,
     "The residency it was made with, RAM or VRAM. Calls `usearch_arena_residency`.", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyMethodDef Arena_methods[] = {
    {"close", (PyCFunction)Arena_close, METH_NOARGS, doc_Arena_close},
    {"__enter__", (PyCFunction)Arena_enter, METH_NOARGS, NULL},
    {"__exit__", (PyCFunction)Arena_exit, METH_FASTCALL, NULL},
    {NULL, NULL, 0, NULL},
};

PyTypeObject ArenaType = {
    PyVarObject_HEAD_INIT(NULL, 0) //
        .tp_name = "usearch.Arena",
    .tp_doc = doc_Arena,
    .tp_basicsize = sizeof(Arena),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = Arena_tp_new,
    .tp_dealloc = (destructor)Arena_dealloc,
    .tp_methods = Arena_methods,
    .tp_getset = Arena_getset,
};

usearch_arena_t usearch_py_arena_handle(PyObject* arena) { return arena ? ((Arena*)arena)->handle : NULL; }

PyObject* usearch_py_arena_for_call(usearch_py_receiver_t const* receiver, PyObject* object) {
    PyObject* arena = NULL;
    if (object && object != Py_None) {
        if (!PyObject_TypeCheck(object, &ArenaType)) {
            PyErr_Format(PyExc_TypeError, "the 'arena' argument must be an Arena, got %S", Py_TYPE(object));
            return NULL;
        }
        Executor const* const served = atomic_load(&((Arena*)object)->vram_executor);
        if (served && served != receiver->executor_object)
            return usearch_py_raise(usearch_status_device_k, "the arena serves another executor's calls"), NULL;
        // Dropped exports still held wait for their consumers' kernels, which may still read them
        usearch_status_t const followed = arena_follow_unfollowed((Arena*)object);
        if (followed != usearch_status_success_k)
            return usearch_py_raise(followed, "the arena's stream could not wait for a dropped export's consumer"),
                   NULL;
        arena = Py_NewRef(object);
    }
    else {
        // A call naming no arena makes one in RAM, which its result alone holds
        int const on = Py_IS_TYPE(receiver->origin, &OnType) || Py_IS_TYPE(receiver->origin, &DeferredOnType);
        arena = arena_new(on ? (PyObject*)((On*)receiver->origin)->executor : Py_None, usearch_residency_ram_k);
        if (!arena) return NULL;
    }
    return arena;
}

int usearch_py_call_hold_arena(usearch_py_receiver_t const* receiver, usearch_py_call_t* call, PyObject* object) {
    call->arena = usearch_py_arena_for_call(receiver, object);
    if (!call->arena) return -1;
    // The call's rewind makes the next generation; a racing rewind can only make the result stale
    call->generation = usearch_arena_generation(((Arena*)call->arena)->handle) + 1;
    return 0;
}

void* usearch_py_call_arena(usearch_py_receiver_t const* receiver, usearch_py_call_t* call, PyObject* object,
                            PyTypeObject* type) {
    if (usearch_py_call_hold_arena(receiver, call, object) != 0) return NULL;
    // Every result over an arena leads with the arena and its generation, as an `ArenaBuffer` does.
    ArenaBuffer* const result = (ArenaBuffer*)usearch_py_call_result(call, type);
    if (!result) return NULL;
    // The result belongs to the generation this call makes once submitted.
    result->arena = Py_NewRef(call->arena);
    result->generation = call->generation;
    return result;
}

int usearch_py_view_hold(PyObject* view) {
    ArenaBuffer const* const viewed = (ArenaBuffer const*)view;
    return arena_hold_outputs(viewed->arena, viewed->generation);
}

void usearch_py_view_release(PyObject* view) {
    usearch_arena_release_outputs(((Arena*)((ArenaBuffer const*)view)->arena)->handle);
}

int usearch_py_refuse_host_read(PyObject* arena) {
    DLDevice const device = arena_dlpack_device(arena);
    if (device.device_type == kDLCPU) return 0;
    return usearch_py_raise(usearch_status_device_k, "the host may not read the memory of %s:%d; read `__dlpack__`",
                            dlpack_vendor_name(device), device.device_id);
}

int usearch_py_view_hold_for_host(PyObject* view) {
    if (usearch_py_view_hold(view) != 0) return -1;
    if (usearch_py_refuse_host_read(((ArenaBuffer const*)view)->arena) == 0) return 0;
    usearch_py_view_release(view);
    return -1;
}

#pragma endregion Arenas

PyObject* usearch_py_names_to_object(size_t (*read)(char*, size_t)) {
    for (size_t capacity = 64;; capacity *= 2) {
        char* const names = (char*)PyMem_Malloc(capacity);
        if (!names) return PyErr_NoMemory();
        int const fits = read(names, capacity) + 1 < capacity;
        PyObject* const listed = fits ? PyUnicode_FromString(names) : NULL;
        PyMem_Free(names);
        if (fits) return listed;
    }
}

char const doc_getattr[] =                                                              //
    "__getattr__(name, /) -> object\n"                                                  //
    "\n"                                                                                //
    "Computes the module attributes a read may open something for: `gpu_devices` and\n" //
    "`capabilities_available`. Calls the C function of that name.";

PyObject* api_getattr(PyObject* self, PyObject* name) {
    if (PyUnicode_Check(name) && PyUnicode_CompareWithASCIIString(name, "gpu_devices") == 0) return gpu_devices_list();
    if (PyUnicode_Check(name) && PyUnicode_CompareWithASCIIString(name, "capabilities_available") == 0)
        return usearch_py_names_to_object(usearch_capabilities_available);
    return PyErr_Format(PyExc_AttributeError, "module 'usearch' has no attribute %R", name);
}
