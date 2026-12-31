/**
 *  @file python/lib.c
 *  @author Ash Vardanian
 *  @date August 16, 2026
 *  @brief The module-init glue - `PyModuleDef`, type registration, and `PyInit_lib`.
 *
 *  Every modality contributes rows to one table here and its verbs to one file beside this
 *  one, so a modality joining the library touches two lines of glue and nothing else.
 */
#include "lib.h" // `api_device_from_name` - the module's functions

static char const doc_module[] =                                                             //
    "One Proximity Graph for Search & Sparse Products across RAM, VRAM & NVMe.\n"            //
    "\n"                                                                                     //
    "One index type per modality, each sitting directly on the stable C ABI. Every verb\n"   //
    "is a batch over buffer-protocol inputs, so a memory-mapped dataset reaches the index\n" //
    "with no reshape and no copy, and NumPy is never required.";

/** One type the module readies, the name it exports it under, and the layout of a struct sequence. */
static struct {
    char const* name;
    PyTypeObject* type;

    /** NULL for every type but a struct sequence. */
    PyStructSequence_Desc* layout;
} const module_types[] = {
    {"Key", &KeyType, NULL},
    {"Match", &MatchType, &usearch_py_match_desc},
    {"Matches", &MatchesType, NULL},
    {"Executor", &ExecutorType, NULL},
    {"Arena", &ArenaType, NULL},
    {"GPUDevice", &GPUDeviceType, &usearch_py_gpu_device_desc},
    {"ArenaBuffer", &ArenaBufferType, NULL},
    {"DenseVectors", &DenseVectorsType, NULL},
    {"DenseProducts", &DenseProductsType, NULL},
    {"Monolith", &MonolithType, NULL},
    {"Deferred", &DeferredType, NULL},
    {"On", &OnType, NULL},
    {"DeferredOn", &DeferredOnType, NULL},
    {"Batch", &BatchType, NULL},

    {"DenseIndex", &DenseIndexType, NULL},
    {"DenseMetadata", &DenseMetadataType, &usearch_py_dense_metadata_desc},
    {"DenseIndexDescription", &DenseIndexDescriptionType, NULL},
    {"DenseReachability", &DenseReachabilityType, NULL},
    {"RefineReport", &RefineReportType, NULL},
    {"Sample", &SampleType, NULL},
    {"DenseTraversalStats", &DenseTraversalStatsType, NULL},
    {"DenseRefinePlan", &DenseRefinePlanType, NULL},
    {"DenseReshardPlan", &DenseReshardPlanType, NULL},
    {"DenseCursor", &DenseCursorType, NULL},
    {"DenseBatch", &DenseBatchType, NULL},
    {"DenseSearchStream", &DenseSearchStreamType, NULL},

    {"SequenceIndex", &SequenceIndexType, NULL},
    {"SequenceMetadata", &SequenceMetadataType, &usearch_py_sequence_metadata_desc},
    {"SequenceIndexDescription", &SequenceIndexDescriptionType, NULL},
    {"SequenceRefinePlan", &SequenceRefinePlanType, NULL},
    {"SequenceReshardPlan", &SequenceReshardPlanType, NULL},
    {"SequenceCursor", &SequenceCursorType, NULL},

    {"ShapesIndex", &ShapesIndexType, NULL},
    {"ShapesMetadata", &ShapesMetadataType, &usearch_py_shapes_metadata_desc},
    {"ShapesIndexDescription", &ShapesIndexDescriptionType, NULL},
    {"ShapesRefinePlan", &ShapesRefinePlanType, NULL},
    {"ShapesReshardPlan", &ShapesReshardPlanType, NULL},
    {"ShapesCursor", &ShapesCursorType, NULL},

    {"GeospatialIndex", &GeospatialIndexType, NULL},
    {"GeospatialMetadata", &GeospatialMetadataType, &usearch_py_geospatial_metadata_desc},
    {"GeospatialIndexDescription", &GeospatialIndexDescriptionType, NULL},
    {"GeospatialRefinePlan", &GeospatialRefinePlanType, NULL},
    {"GeospatialReshardPlan", &GeospatialReshardPlanType, NULL},
    {"GeospatialCursor", &GeospatialCursorType, NULL},
};

static PyMethodDef module_methods[] = {
    {"device_from_name", (PyCFunction)api_device_from_name, METH_O, doc_device_from_name},
    {"__getattr__", (PyCFunction)api_getattr, METH_O, doc_getattr},
    {NULL, NULL, 0, NULL},
};

/** The masks of what this build holds, each an attribute the import sets. */
static struct {
    char const* name;
    uint64_t (*read)(void);
} const module_masks[] = {
    {"dense_dtypes_compiled", usearch_dense_dtypes_compiled},
    {"shapes_metrics_compiled", usearch_shapes_metrics_compiled},
    {"shapes_dtypes_compiled", usearch_shapes_dtypes_compiled},
    {"sequence_metrics_compiled", usearch_sequence_metrics_compiled},
    {"geospatial_relations_compiled", usearch_geospatial_relations_compiled},
};

// The dotted name the extension is built as, so `lib.__name__` agrees with where the import
// machinery found it. The types keep the undotted `usearch.` prefix in their `tp_name`, which
// is where the package re-exports them and therefore where `pickle` looks.
static PyModuleDef module_definition = {
    PyModuleDef_HEAD_INIT, .m_name = "usearch.lib", .m_doc = doc_module, .m_size = -1, .m_methods = module_methods,
};

PyMODINIT_FUNC PyInit_lib(void) {
    size_t const types_count = usearch_py_table_size_(module_types);
    for (size_t type_index = 0; type_index != types_count; ++type_index) {
        PyTypeObject* const type = module_types[type_index].type;
        PyStructSequence_Desc* const layout = module_types[type_index].layout;
        if ((layout ? PyStructSequence_InitType2(type, layout) : PyType_Ready(type)) < 0) return NULL;
    }

    PyObject* const module = PyModule_Create(&module_definition);
    if (!module) return NULL;

#ifdef Py_GIL_DISABLED
    // Index handles are shareable across threads by contract, and every blocking verb drops
    // the GIL around its call, so nothing here needs the interpreter lock to stay correct.
    PyUnstable_Module_SetGIL(module, Py_MOD_GIL_NOT_USED);
#endif

    if (usearch_py_register_error_types(module) < 0 || usearch_py_register_enums(module) < 0 ||
        PyModule_AddStringConstant(module, "__version__", usearch_version_name()) < 0 ||
        PyModule_AddStringConstant(module, "version", usearch_version_name()) < 0)
        goto failed;

    PyObject* const compiled = usearch_py_names_to_object(usearch_capabilities_compiled);
    int const listed = PyModule_AddObjectRef(module, "capabilities_compiled", compiled);
    Py_XDECREF(compiled);
    if (listed < 0) goto failed;

    for (size_t mask = 0; mask != usearch_py_table_size_(module_masks); ++mask) {
        PyObject* const value = PyLong_FromUnsignedLongLong(module_masks[mask].read());
        int const added = PyModule_AddObjectRef(module, module_masks[mask].name, value);
        Py_XDECREF(value);
        if (added < 0) goto failed;
    }

    for (size_t type_index = 0; type_index != types_count; ++type_index) {
        char const* const name = module_types[type_index].name;
        if (PyModule_AddObjectRef(module, name, (PyObject*)module_types[type_index].type) < 0) goto failed;
    }
    return module;

failed:
    Py_DECREF(module);
    return NULL;
}
