"""The Mojo binding's tests, in the shape `c/test.c` already uses.

Mojo has no `mojo test` subcommand and no test discovery, so every check below is registered in
`main` and one that is not silently never runs. The pure-logic group needs no library loaded; the
rest exercise the C ABI directly and are skipped when nothing is on the loader path.
"""

from std.atomic import Atomic
from std.ffi import c_int, c_size_t
from std.memory import stack_allocation
from std.os import getenv, listdir, remove, rmdir
from std.os.path import exists
from std.runtime._asyncrt import create_raising_task
from std.tempfile import mkdtemp
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from usearch import (
    Admission,
    BytesView,
    VRAMOptions,
    CPUClass,
    GPUClass,
    GPUDevice,
    GPUVendor,
    SequenceCosts,
    SequenceIndex,
    SequenceMetric,
    SequenceOptions,
    SequenceRefineConfig,
    SequenceRefinePlan,
    SequenceReshardConfig,
    SequenceReshardPlan,
    TapeBuilder,
    sequence_metadata_read_buffer,
    sequence_reshard,
    sequence_reshard_plan_finish_deferred,
    Arena,
    Continuation,
    DenseIndex,
    DenseInsertConfig,
    DenseMetric,
    DenseMultiplyConfig,
    DenseOptions,
    DenseRefineConfig,
    DenseRefinePlan,
    DenseReshardConfig,
    DenseReshardPlan,
    DenseSampleConfig,
    DenseSearchConfig,
    DenseTraversalStats,
    Error,
    Executor,
    Key,
    Library,
    Mood,
    NVMEClass,
    NVMEOptions,
    Phase,
    PhaseProgress,
    PredicateArguments,
    PredicateCost,
    RefineVerdict,
    ProgressArguments,
    RAMOptions,
    Residency,
    RowsView,
    ScalarKind,
    Status,
    Traversal,
    dense_metadata_read_buffer,
    dense_reshard,
    dense_reshard_deferred,
    dense_reshard_plan_finish_deferred,
    GeospatialIndex,
    GeospatialObservation,
    GeospatialOptions,
    GeospatialRefineConfig,
    GeospatialRefinePlan,
    GeospatialRelation,
    GeospatialSearchConfig,
    GeospatialTerrain,
    ShapesIndex,
    ShapesMetric,
    ShapesOptions,
    ShapesRefineConfig,
    ShapesRefinePlan,
    TapeView,
    geospatial_metadata_read_buffer,
    geospatial_reshard,
    shapes_metadata_read_buffer,
    shapes_reshard,
)
from usearch.types import NULL_ADDRESS


comptime library_missing_k = "the shared library is not on the loader path"

# region Shared Testing
def _skipped(reason: String):
    """Announces a skipped test, so a run shows what it left out rather than passing in silence."""
    print("skipped:", reason)


def _split_mix_bits(value: UInt64) -> UInt64:
    """SplitMix64's finalizer, a bijection that spreads every input bit over all 64 output bits."""
    var mixed = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EB
    return mixed ^ (mixed >> 31)


def _stream_key(seed: UInt64, name: String, index: UInt64 = 0) -> UInt64:
    """The `index`-th stream of the family `name` under `seed`, identical in C, C++, Rust and Python."""
    var hashed: UInt64 = 0xCBF29CE484222325
    for byte in name.as_bytes():
        hashed = (hashed ^ UInt64(byte)) * 0x100000001B3
    return _split_mix_bits(_split_mix_bits(seed ^ hashed) + index)


# endregion Shared Testing


# region Vocabulary


def _library_is_present() raises -> Bool:
    """Whether the shared library is on the loader path; any other failure to load it raises rather than skips."""
    try:
        _ = Library()
        return True
    except error:
        if error.status != Status.LIBRARY_MISSING:
            raise error
        return False


def test_names_round_trip_through_the_library_and_refuse_strangers() raises:
    """Every enum spells and parses through the C name tables, which own the vocabulary."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    assert_equal(library.status_name(Status.READ_ONLY), "read-only", "a status")
    assert_equal(library.status_name(Status.DEFERRED), "deferred", "the one non-final status")
    assert_equal(library.status_name(Status(99)), "unrecognized", "a code no status holds")
    assert_true(library.status_from_name("config-mismatch") == Status.CONFIG_MISMATCH, "and back")
    var refusal = Status.SUCCESS
    try:
        _ = library.status_from_name(StringSpan[ImmUntrackedOrigin]())
    except error:
        refusal = error.status
    assert_true(refusal == Status.INVALID_ARGUMENT, "an empty status name is refused")
    assert_equal(library.dtype_name(ScalarKind.BF16), "bf16", "a dtype")
    assert_true(library.dtype_from_name("u1x8") == ScalarKind.U1X8, "and back")
    assert_true(library.dtype_from_name("i32") == ScalarKind.I32, "the geospatial coordinates")
    assert_equal(library.mood_name(Mood.SPINNING), "spinning", "a mood")
    assert_true(library.mood_from_name("parked") == Mood.PARKED, "and back")
    assert_equal(library.residency_name(Residency.VRAM), "vram", "a residency")
    assert_equal(library.traversal_name(Traversal.SCAN), "scan", "a traversal")
    assert_true(library.traversal_from_name("walk") == Traversal.WALK, "and back")
    assert_equal(library.dense_metric_name(DenseMetric.JACCARD), "jaccard", "a metric")
    assert_true(library.dense_metric_from_name("euclidean") == DenseMetric.EUCLIDEAN, "and back")
    assert_equal(library.phase_name(Phase.RESTITCH), "restitch", "a phase")
    assert_true(library.phase_from_name("gather") == Phase.GATHER, "and back")
    assert_equal(library.refine_verdict_name(RefineVerdict.STALLED), "stalled", "a verdict")
    assert_true(library.refine_verdict_from_name("converged") == RefineVerdict.CONVERGED, "and back")
    assert_equal(library.cpu_class_name(CPUClass.AMD_GENOA), "amd-genoa", "a CPU class")
    assert_true(library.cpu_class_from_name("aws-g5") == CPUClass.AWS_G5, "and back")
    assert_equal(library.gpu_class_name(GPUClass.NVIDIA_RUBIN), "nvidia-rubin", "a GPU class")
    assert_true(library.gpu_class_from_name("amd-cdna4") == GPUClass.AMD_CDNA4, "and back")
    assert_equal(library.gpu_vendor_name(GPUVendor.APPLE), "apple", "a GPU vendor")
    assert_equal(library.nvme_class_name(NVMEClass.LINUX_AIO), "linux-aio", "an NVMe I/O engine")
    assert_true(library.capabilities_compiled().startswith("serial"), "the capabilities of the build")
    assert_true(library.capabilities_available().startswith("serial"), "the capabilities of the machine")


def test_dtype_widths_round_sub_byte_rows_up() raises:
    """A packed row is measured in whole bytes, however few bits a dimension takes."""
    assert_equal(
        ScalarKind.F32.bytes_for_columns(96),
        384,
        "f32 is four bytes a dimension",
    )
    assert_equal(
        ScalarKind.U1X8.bytes_for_columns(96),
        12,
        "eight bit dimensions share a byte",
    )
    assert_equal(
        ScalarKind.U1X8.bytes_for_columns(1),
        1,
        "a single bit still costs a byte",
    )
    assert_equal(ScalarKind.NVFP4.bits_per_scalar(), 0, "a shared scale has no fixed per-scalar width")
    assert_equal(ScalarKind.NVFP4.bytes_for_columns(16), 9, "each block adds a scale byte")
    assert_equal(ScalarKind.U4X2.bytes_for_columns(3), 2, "an odd nibble count rounds up")


def test_dtypes_follow_their_element_types() raises:
    """A Mojo element type names the kind it stores one-to-one, and reads only rows it can hold whole."""
    assert_true(ScalarKind.of[DType.float32]() == ScalarKind.F32, "float32 stores f32")
    assert_true(ScalarKind.of[DType.bfloat16]() == ScalarKind.BF16, "bfloat16 stores bf16")
    assert_true(ScalarKind.of[DType.float8_e4m3fn]() == ScalarKind.E4M3, "the FP8 dtypes store FP8")
    assert_true(ScalarKind.of[DType.int32]() == ScalarKind.I32, "int32 stores i32")
    assert_true(ScalarKind.of[DType.int64]() == ScalarKind.UNKNOWN, "int64 stores no kind")
    assert_true(ScalarKind.F16.stores[DType.float16](), "f16 rows read as float16")
    assert_true(ScalarKind.U1X8.stores[DType.uint8](), "packed bits read as bytes")
    assert_true(ScalarKind.NVFP4.stores[DType.uint8](), "scaled nibbles read as bytes")
    assert_false(ScalarKind.U8.stores[DType.float32](), "bytes never read as floats")


def test_keys_hold_integer_identities() raises:
    """An integer identity occupies bytes 8 through 15, most significant byte first."""
    var key = Key(integer=42)
    assert_equal(key.as_integer().value(), UInt64(42), "the identity round-trips")
    assert_equal(key.leading, UInt64(0), "the leading bytes stay zeroed")
    assert_false(
        Key(1, 0).as_integer(),
        "a key using its leading bytes has no integer identity",
    )
    var bytes = Pointer(to=key).unsafe_bitcast[UInt8]()
    assert_equal(
        bytes[unsafe_offset=15],
        UInt8(42),
        "the identity's low byte is the key's last",
    )
    for index in range(15):
        assert_equal(
            bytes[unsafe_offset=index],
            UInt8(0),
            "every other byte stays zeroed",
        )
    assert_true(
        Key(integer=42) == Key(integer=42),
        "two keys of one identity compare equal",
    )


def test_keys_render_as_dashed_uuids() raises:
    """A key prints as the lowercase dashed UUID the C header calls canonical."""
    assert_equal(String(Key(integer=42)), "00000000-0000-0000-0000-00000000002a", "an integer identity")
    assert_equal(String(Key(1, 0)), "01000000-0000-0000-0000-000000000000", "a leading byte")


def test_text_tape_counts_bytes_across_empty_entries() raises:
    """Empty entries repeat their offset and a null byte belongs to the text."""
    var tape = TapeBuilder[DType.uint8]()
    tape.append("café")
    tape.append("")
    tape.append("a\0b")
    assert_equal(tape.offsets, [UInt64(0), 5, 5, 8])
    assert_equal(String(unsafe_from_utf8=Span(tape.elements)), "caféa\0b")


def test_empty_placements_derive_defaults() raises:
    """Cleared lists still have storage, but name no domains, devices or paths."""
    var ids: List[Int32] = [1]
    ids.clear()
    assert_true(not RAMOptions.on(ids).memory_domains)
    assert_true(not VRAMOptions.on(ids).devices)
    var paths = List[BytesView[ImmUntrackedOrigin]](capacity=1)
    assert_true(not NVMEOptions.on(paths).paths)


def test_rows_derive_contiguous_strides() raises:
    """A flat list read as rows reports the row count its width implies."""
    var rows = [Float32(1), 2, 3, 4, 5, 6]
    var view = RowsView.of(rows, 3)
    assert_equal(Int(view.rows), 2, "six scalars of width three are two rows")
    assert_equal(Int(view.columns), 3, "the width is held verbatim")
    assert_equal(Int(view.stride), 12, "the stride is the natural row width, since zero repeats a row")
    assert_true(view.dtype == ScalarKind.F32, "the kind follows the element type")


def _stop_at_first_report(completed: Int, total: Int, reports: Pointer[Int, MutAnyOrigin]) -> Continuation:
    """Counts its reports and stops the call at the first one."""
    reports[] += 1
    return Continuation.CANCEL


def _basis(library: Library) raises -> DenseIndex:
    """Builds the two-entry inner-product index over the identity basis most verbs below score against.

    Args:
        library: The loaded engine, kept so the shared object stays mapped.

    Returns:
        An index holding `[1, 0]` under key zero and `[0, 1]` under key one.
    """
    var index = DenseIndex.init_ram(library, DenseOptions(2, DenseMetric.INNER, values_per_key=2))
    index.reserve(2)
    var rows = [Float32(1), 0, Float32(0), 1]
    var keys = [Key(integer=0), Key(integer=1)]
    index.insert(keys, RowsView.of(rows, 2))
    return index^


def test_progress_cancels_a_search() raises:
    """A handler answering `CANCEL` at its first report stops the search, which raises `CANCELLED`."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var queries = List[Float32]()
    for _ in range(16):
        queries.append(0)
        queries.append(1)
    var reports = stack_allocation[1, Int]().unsafe_origin_cast[MutAnyOrigin]()
    reports[unsafe_offset=0] = 0
    var arena = Arena(library)
    var status = Status.SUCCESS
    try:
        _ = index.search(
            RowsView.of(queries, 2),
            1,
            arena,
            DenseSearchConfig(progress=ProgressArguments.of[_stop_at_first_report](reports)),
        )
    except error:
        status = error.status
    assert_true(status == Status.CANCELLED, "the search stops when its handler cancels")
    assert_equal(reports[unsafe_offset=0], 1, "and the handler hears no report after cancelling")


def _has_parity(key: Key, parity: Pointer[UInt64, ImmAnyOrigin]) -> Bool:
    """Whether the key's integer identity has the given parity."""
    return key.as_integer().value() % 2 == parity[]


def _admit_parity(
    keys: Span[Key, ImmUntrackedOrigin],
    admissions: Span[Admission, MutUntrackedOrigin],
    parity: Pointer[UInt64, ImmAnyOrigin],
):
    """Admits the keys whose integer identity has the given parity."""
    for position in range(len(keys)):
        admissions[position] = Admission.ADMIT if _has_parity(keys[position], parity) else Admission.REJECT


def test_predicate_filters_keys() raises:
    """A per-key and a batch Mojo predicate admitting odd keys each leave only those among every query's matches."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = DenseIndex.init_ram(library, DenseOptions(2))
    index.reserve(4)
    var rows = [Float32(1), 0, Float32(0), 1, Float32(1), 1, Float32(2), 1]
    var keys = [Key(integer=0), Key(integer=1), Key(integer=2), Key(integer=3)]
    index.insert(keys, RowsView.of(rows, 2))
    var parity = stack_allocation[1, UInt64]().unsafe_origin_cast[MutAnyOrigin]()
    parity[unsafe_offset=0] = 1
    var arena = Arena(library)
    var predicates = [PredicateArguments.each[_has_parity](parity), PredicateArguments.batch[_admit_parity](parity)]
    assert_true(predicates[0].cost == PredicateCost.CHEAP, "a per-key predicate is cheap")
    assert_true(predicates[1].cost == PredicateCost.EXPENSIVE, "and a batch one expensive unless told otherwise")
    for predicate in predicates:
        var matches = index.search(
            RowsView.of(rows, 2), 4, arena, DenseSearchConfig(traversal=Traversal.SCAN, predicate=predicate)
        )
        for query in range(4):
            var found = matches.query_keys(query)
            assert_equal(len(found), 2, "both odd keys and neither even one")
            for position in range(len(found)):
                assert_equal(found[position].as_integer().value() % 2, UInt64(1), "only odd keys are reported")


struct _Watched(Movable):
    """A handler's state that notes in the caller's slot once Mojo frees it."""

    var key: UInt64
    var freed: Pointer[Int, MutUntrackedOrigin]

    def __init__(out self, key: UInt64, freed: Pointer[Int, MutUntrackedOrigin]):
        self.key = key
        self.freed = freed

    def __deinit__(deinit self):
        self.freed[] += 1


def _differs_while_alive(key: Key, denied: Pointer[_Watched, ImmAnyOrigin]) -> Bool:
    """Whether the key is not the denied one; a freed state admits nothing."""
    return denied[].freed[] == 0 and key.as_integer().value() != denied[].key


def _cancel_once_freed(completed: Int, total: Int, watched: Pointer[_Watched, MutAnyOrigin]) -> Continuation:
    """Lets the call run while its state is alive."""
    return Continuation.CONTINUE if watched[].freed[] == 0 else Continuation.CANCEL


def test_handlers_keep_their_state_alive() raises:
    """A predicate's and a progress handler's local states live until the search that reads them is final."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var queries = [Float32(1), 1]
    var arena = Arena(executor, Residency.RAM)
    var freed = stack_allocation[2, Int]()
    freed[unsafe_offset=0] = 0
    freed[unsafe_offset=1] = 0
    var denied = _Watched(1, Pointer(to=freed[unsafe_offset=0]))
    var predicate = PredicateArguments.each[_differs_while_alive](Pointer(to=denied))
    var found = index.search(RowsView.of(queries, 2), 2, arena, DenseSearchConfig(predicate=predicate))
    assert_equal(len(found.query_keys(0)), 1, "a live state leaves out its one key")

    var denied_later = _Watched(0, Pointer(to=freed[unsafe_offset=1]))
    var watched = _Watched(0, Pointer(to=freed[unsafe_offset=1]))
    var searched = index.deferred(executor).search(
        RowsView.of(queries, 2),
        2,
        arena,
        DenseSearchConfig(
            predicate=PredicateArguments.each[_differs_while_alive](Pointer(to=denied_later)),
            progress=ProgressArguments.of[_cancel_once_freed](Pointer(to=watched)),
        ),
    )
    assert_equal(len(searched.wait().query_keys(0)), 1, "and so do both states of a deferred search")


def test_gpu_devices_answer_to_their_names() raises:
    """The listing fills no more entries than it is given, and a vendor's name reads as a position in it."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var devices = List[GPUDevice]()
    for _ in range(4):
        devices.append(GPUDevice())
    var count = library.gpu_devices(devices)
    for position in range(min(count, len(devices))):
        assert_true(devices[position].memory_bytes > 0 and devices[position].name().byte_length() > 0)
        if devices[position].vendor == GPUVendor.NVIDIA:
            var name = String("cuda:", devices[position].vendor_ordinal)
            assert_equal(Int(library.device_from_name(name)), position)
    var refusals = List[Status]()
    for name in ["cuda", "cuda:4096"]:
        try:
            _ = library.device_from_name(name)
        except error:
            refusals.append(error.status)
    assert_true(refusals == [Status.INVALID_ARGUMENT, Status.DEVICE])


def test_caller_thread_executor_drives_every_verb() raises:
    """The executor that owns nothing runs a verb inline instead of being refused."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var inline = Executor(library)
    var index = DenseIndex.init_ram(library, DenseOptions(2, DenseMetric.EUCLIDEAN))
    var on = index.on(inline)
    on.reserve(2)
    var rows = [Float32(0), 0, Float32(5), 5]
    var keys = [Key(integer=1), Key(integer=2)]
    on.insert(keys, RowsView.of(rows, 2))
    assert_equal(on.count(Key(integer=2)), 1, "the inline lookup sees the entry")

    var query = [Float32(4), 4]
    var arena = Arena(inline, Residency.RAM)
    var matches = on.search(RowsView.of(query, 2), 1, arena)
    assert_true(matches.key(0, 0) == Key(integer=2), "the inline walk still finds the nearest entry")
    inline.drain(Mood.SPINNING)


def test_nvme_executors_open_the_named_engine() raises:
    """An NVMe executor opens the engine it names, and carries its ceiling across."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    _ = Executor.for_nvme(library, threads=1, nvme_class=NVMEClass.POSIX)
    var status = Status.SUCCESS
    try:
        _ = Executor.for_nvme(library, cpu_class_ceiling=CPUClass(11))
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "a ceiling no class takes is refused")


def test_shapes_the_lengths_cannot_support_are_refused() raises:
    """A width that does not divide its run is refused here rather than divided by."""
    var rows = [Float32(1), 2, 3, 4, 5, 6]
    var status = Status.SUCCESS
    try:
        _ = RowsView.of(rows, 4)
    except error:
        status = error.status
    assert_true(status == Status.SHAPE_MISMATCH, "six scalars are no whole rows of four")

    status = Status.SUCCESS
    try:
        _ = RowsView.of(rows, 0)
    except error:
        status = error.status
    assert_true(status == Status.SHAPE_MISMATCH, "a zero width would be a division")

    var packed = List[UInt8](length=9, fill=0)
    for width in [8, 20]:
        status = Status.SUCCESS
        try:
            _ = RowsView.of[kind=ScalarKind.NVFP4](Span(packed), width)
        except error:
            status = error.status
        assert_true(status == Status.SHAPE_MISMATCH, "NVFP4 needs whole 16-scalar blocks")


def test_telemetry_starts_at_an_untaken_walk() raises:
    """An unwritten telemetry slot reads as a walk that never ran."""
    var stats = DenseTraversalStats()
    assert_equal(Int(stats.visited_members), 0, "nothing visited")
    assert_equal(Int(stats.computed_distances), 0, "nothing computed")


# endregion Vocabulary

# region Engine


def test_engine_round_trips_when_present() raises:
    """Builds a three-vector index, searches it, and reads one row back out."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = DenseIndex.init_ram(library, DenseOptions(3))
    var on = index.on(executor)
    on.reserve(3)

    var rows = [Float32(1), 0, 0, Float32(0), 1, 0, Float32(0), 0, 1]
    var keys = [Key(integer=0), Key(integer=1), Key(integer=2)]
    var stats = DenseTraversalStats()
    on.insert(keys, RowsView.of(rows, 3), DenseInsertConfig(stats=Pointer(to=stats)))
    var description = on.describe()
    assert_equal(Int(description.size), 3, "the index reports what it stored")
    assert_equal(Int(description.metadata.dimensions), 3, "the geometry froze at three")
    assert_true(description.metadata.quantization == ScalarKind.BF16, "an index left alone stores bf16")
    assert_true(description.metadata.metric == DenseMetric.ANGULAR, "and scores angular distances")
    assert_true(
        library.cpu_class_name(description.cpu_class) != "unknown", "a host index names the class it dispatched to"
    )

    var query = [Float32(1), 0, 0]
    var arena = Arena(executor, Residency.RAM)
    var matches = on.search(RowsView.of(query, 3), 2, arena, DenseSearchConfig(stats=Pointer(to=stats)))
    assert_equal(len(matches), 1, "one query answered")
    assert_equal(len(matches.query_keys(0)), 2, "the one query filled its own output")
    assert_true(matches.key(0, 0) == Key(integer=0), "the nearest entry is the query itself")
    assert_equal(Int(stats.computed_distances), 3, "the walk reported what it computed")
    var counted = on.search(RowsView.of(query, 3), 0, arena)
    assert_equal(len(counted.query_keys(0)), 0, "a zero wanted lands only the counts")

    var exported = on.get[DType.float32](Key(integer=0), arena)
    assert_equal(len(exported), 1, "one entry sits under that key")
    assert_equal(len(exported[0]), 3, "three values wide")
    assert_equal(exported[0][0], Float32(1), "the stored vector is read in place from the arena")
    assert_equal(on.count(Key(integer=0)), 1, "and the count agrees")
    var absent = on.get[DType.float32](Key(integer=9), arena)
    assert_equal(len(absent), 0, "an absent key exports nothing")


def test_width_mismatch_is_refused_by_the_engine() raises:
    """The binding passes the caller's width through, and the engine refuses one that disagrees."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var narrow = [Float32(1), 0, 0]
    var arena = Arena(library)
    var status = Status.SUCCESS
    try:
        _ = index.search(RowsView.of(narrow, 3), 1, arena)
    except error:
        status = error.status
    assert_true(status == Status.SHAPE_MISMATCH, "a three-wide query cannot search a two-wide index")


def test_negative_counts_are_refused() raises:
    """A negative count raises before C can read it as a huge one, whether nested, blocking or deferred."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var refusals = List[String]()
    try:
        _ = Executor.for_ram(library, threads=1, scratch_limit=-1)
    except error:
        refusals.append(String(error))
    var index = _basis(library)
    try:
        _ = index.refine(DenseRefineConfig(memory_limit=-1))
    except error:
        refusals.append(String(error))
    var executor = Executor.for_ram(library, threads=1)
    var reserved = index.deferred(executor).reserve(-1)
    try:
        reserved.wait()
    except error:
        refusals.append(String(error))
    var reason = "]: Counts and limits must not be negative"
    assert_equal(
        refusals,
        [
            "USearch: invalid-argument [usearch_executor_for_ram" + reason,
            "USearch: invalid-argument [usearch_dense_refine" + reason,
            "USearch: invalid-argument [usearch_dense_reserve" + reason,
        ],
    )


def _compiled(mask: UInt64, code: c_int) -> Bool:
    """Whether a mask of compiled members holds the one of `code`."""
    return (mask >> UInt64(code)) & 1 != 0


def test_get_exports_nvfp4_blocks() raises:
    """Sixteen four-bit scalars and their scale occupy nine bytes."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if not _compiled(library.dense_dtypes_compiled(), ScalarKind.NVFP4.code):
        _skipped("built without nvfp4 in USEARCH_DENSE_DTYPES")
        return
    var index = DenseIndex.init_ram(library, DenseOptions(16, quantization=ScalarKind.NVFP4))
    index.reserve(1)
    var key = Key(integer=1)
    var values = List[Float32](length=16, fill=1)
    index.insert([key], RowsView.of(values, 16))
    var arena = Arena(library)
    var packed = index.get[DType.uint8, kind=ScalarKind.NVFP4](key, arena)
    assert_equal(len(packed), 1)
    assert_equal(packed.columns(), 16)
    assert_equal(len(packed[0]), 9)


def test_get_exports_every_entry_under_a_key() raises:
    """Get sizes its own output, so every entry sharing a key comes back in one call."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = DenseIndex.init_ram(library, DenseOptions(2, values_per_key=3))
    index.reserve(3)

    var rows = [Float32(1), 0, Float32(2), 0, Float32(3), 0]
    var keys = [Key(integer=7), Key(integer=7), Key(integer=7)]
    index.insert(keys, RowsView.of(rows, 2))
    assert_equal(index.count(Key(integer=7)), 3, "three entries share the one key")

    var arena = Arena(library)
    var exported = index.get[DType.float32](Key(integer=7), arena)
    assert_equal(len(exported), 3, "three entries come back")
    assert_equal(exported.columns(), 2, "each as wide as the engine reports")
    assert_equal(exported[2][0], Float32(3), "in insertion order")


def test_arena_is_reused_and_results_outlive_the_call() raises:
    """A result survives calls on other arenas, and the next call on its own arena rewinds and refills it."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var arena = Arena(library)
    var other = Arena(library)
    assert_true(arena.residency() == Residency.RAM, "an inline arena is host pages")
    assert_true(Executor(library).residency() == Residency.RAM, "the calling thread computes in RAM")

    var first = index.get[DType.float32](Key(integer=0), arena)
    var second = index.get[DType.float32](Key(integer=1), other)
    assert_equal(first[0][0], Float32(1), "the first result survives a later call")
    assert_equal(second[0][1], Float32(1), "which was written in an arena of its own")

    var reused = index.get[DType.float32](Key(integer=1), arena)
    assert_equal(reused[0][1], Float32(1), "the third call refilled the first arena")


def test_results_read_in_loops_keep_their_memory() raises:
    """A result read in a loop, or a span of one iterated alone, keeps the arena and its executor alive."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var query = [Float32(1), 0]

    var executor = Executor.for_ram(library, threads=2)
    var arena = Arena(executor, Residency.RAM)
    var matches = index.on(executor).search(RowsView.of(query, 2), 2, arena)
    var found = 0
    for row in range(len(matches)):
        found += len(matches.query_keys(row))
    assert_equal(found, 2, "both entries rank, and only then may the executor close")

    var other = Executor.for_ram(library, threads=2)
    var spanned = Arena(other, Residency.RAM)
    var ranked = index.on(other).search(RowsView.of(query, 2), 2, spanned)
    var keys = List[Key]()
    for key in ranked.query_keys(0):
        keys.append(key)
    assert_true(keys[0] == Key(integer=0) and keys[1] == Key(integer=1), "the span reads memory still held")


def test_a_receiver_keeps_a_replaced_executor() raises:
    """Giving a variable another executor frees the old one only after the receivers naming it."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var arena = Arena(library)
    var query = [Float32(1), 0]
    var cursor = index.cursor()
    var executor = Executor.for_ram(library, threads=2)
    var blocking = index.on(executor)
    var deferred = index.deferred(executor)
    var walking = cursor.on(executor)
    var executors = executor.shared
    executor = Executor(library)
    assert_equal(Int(executors.count()), 4, "every receiver shares the replaced executor")
    assert_true(blocking.search(RowsView.of(query, 2), 1, arena).key(0, 0) == Key(integer=0))
    var call = deferred.count(Key(integer=0))
    assert_equal(call.wait(), 1)
    assert_equal(len(walking.next_keys(1, arena)), 1)


def test_a_replaced_index_outlives_what_was_made_from_it() raises:
    """Giving a variable another index frees the old one only after its cursors, streams and plans."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var arena = Arena(library)
    var query = [Float32(1), 0]

    var index = _basis(library)
    var walked = index.shared
    var cursor = index.cursor()
    index = DenseIndex.init_ram(library, DenseOptions(2))
    assert_equal(Int(walked.count()), 2, "the cursor shares the replaced index")
    assert_equal(len(cursor.next_keys(4, arena)), 2, "and walks its entries")

    index = _basis(library)
    var refined = index.shared
    var refining = DenseRefinePlan(index, executor)
    _ = index.on(executor).refine(DenseRefineConfig(plan=Pointer(to=refining)))
    index = DenseIndex.init_ram(library, DenseOptions(2))
    assert_equal(Int(refined.count()), 2, "the open plan shares the replaced index")
    _ = refining^
    assert_equal(Int(refined.count()), 1, "until it is dropped")

    var parts = List[DenseIndex]()
    parts.append(_basis(library))
    parts.append(_basis(library))
    var gathered = parts[1].shared
    var gathering = DenseReshardPlan(parts, Span(parts)[0:1], executor)
    parts[1] = DenseIndex.init_ram(library, DenseOptions(2))
    assert_equal(Int(gathered.count()), 2, "the plan shares every index it names")
    _ = gathering^
    assert_equal(Int(gathered.count()), 1, "until it is dropped")

    index = _basis(library)
    var streamed = index.shared
    var holders = 0
    var pulled = 0
    try:
        var stream = index.search_stream(RowsView.of(query, 2))
        index = DenseIndex.init_ram(library, DenseOptions(2))
        holders = Int(streamed.count())
        pulled = len(stream.next(1, arena).query_keys(0))
    except:
        _skipped("search streaming is refused on this machine")
        return
    assert_equal(holders, 2, "the stream shares the replaced index")
    assert_equal(pulled, 1, "and pulls its matches")


def test_gpu_arenas_live_where_their_residency_says() raises:
    """Memory the host may not read is refused as `DEVICE`; Apple's shared memory reads fine."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var streams: List[Int] = [1 << 12]
    var mismatched = Status.SUCCESS
    try:
        _ = Executor.for_vram(library, streams=streams)
    except error:
        mismatched = error.status
    assert_true(mismatched == Status.SHAPE_MISMATCH, "streams beside no named device must be refused")
    var gpu: Executor
    try:
        gpu = Executor.for_vram(library)
    except:
        _skipped("no GPU device")
        return
    var refusal = Status.SUCCESS
    try:
        _ = Arena(gpu, Residency.UNKNOWN)
    except error:
        refusal = error.status
    assert_true(refusal == Status.INVALID_ARGUMENT, "an executor's arena names its residency")
    var devices = List[GPUDevice]()
    devices.append(GPUDevice())
    _ = library.gpu_devices(devices)
    var empty = DenseIndex.init_vram(library, DenseOptions(2), VRAMOptions.on([Int32(0)]))
    assert_true(gpu.residency() == Residency.VRAM, "a GPU executor computes in VRAM")
    var device = Arena(gpu, Residency.VRAM)
    var query = [Float32(1), 0]
    var matches = empty.on(gpu).search(RowsView.of(query, 2), 1, device)
    refusal = Status.SUCCESS
    try:
        _ = matches.query_keys(0)
    except error:
        refusal = error.status
    var expected = Status.SUCCESS if devices[0].vendor == GPUVendor.APPLE else Status.DEVICE
    assert_true(refusal == expected, "only a result the host may read is read")
    var pinned = Arena(gpu, Residency.RAM)
    assert_true(pinned.residency() == Residency.RAM, "page-locked memory is RAM")
    var index = DenseIndex.init_ram(library, DenseOptions(2))
    refusal = Status.SUCCESS
    try:
        _ = index.get[DType.float32](Key(integer=1), pinned)
    except error:
        refusal = error.status
    assert_true(refusal == Status.DEVICE, "a GPU executor's arena serves its calls alone")


def test_arena_survives_a_failed_call() raises:
    """An arena stays valid through a refusal, and the next call rewinds and refills it."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var arena = Arena(library)

    var earlier = index.get[DType.float32](Key(integer=0), arena)
    assert_equal(earlier[0][0], Float32(1), "the rows land in the caller's arena")

    var narrow = [Float32(1), 0, 0]
    var status = Status.SUCCESS
    try:
        _ = index.multiply(RowsView.of(narrow, 3), arena)
    except error:
        status = error.status
    assert_true(status == Status.SHAPE_MISMATCH, "a three-wide row cannot multiply a two-wide index")

    var reused = index.get[DType.float32](Key(integer=1), arena)
    assert_equal(reused[0][1], Float32(1), "which the next call rewinds and refills")


def test_buffers_round_trip_through_the_arena() raises:
    """A monolith read in place from the arena loads back with the geometry and entries it froze."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = DenseIndex.init_ram(library, DenseOptions(2, DenseMetric.INNER))
    index.reserve(2)
    var rows = [Float32(1), 2, Float32(3), 4]
    var keys = [Key(integer=5), Key(integer=6)]
    index.insert(keys, RowsView.of(rows, 2))

    var arena = Arena(executor, Residency.RAM)
    var monolith = index.on(executor).save_buffer(arena)
    assert_true(len(monolith.bytes()) != 0, "the monolith holds bytes")
    var frozen = dense_metadata_read_buffer(executor, monolith.bytes())
    assert_equal(Int(frozen.dimensions), 2, "the header names the width")
    assert_true(frozen.metric == DenseMetric.INNER, "and the metric")

    var restored = DenseIndex.load_ram_buffer(executor, monolith.bytes())
    assert_equal(Int(restored.describe().size), 2, "both entries load back")
    var restored_rows = restored.get[DType.float32](Key(integer=6), arena)
    assert_equal(restored_rows[0][1], Float32(4), "with their values")


def test_search_stream_pulls_in_distance_order() raises:
    """Each pull resumes the walk where the last one stopped, until the stream drains."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = DenseIndex.init_ram(library, DenseOptions(2, DenseMetric.EUCLIDEAN))
    index.reserve(2)
    var rows = [Float32(0), 0, Float32(5), 5]
    var keys = [Key(integer=1), Key(integer=2)]
    index.insert(keys, RowsView.of(rows, 2))

    var query = [Float32(4), 4]
    try:
        _ = index.on(executor).search_stream(RowsView.of(query, 2))
    except error:
        assert_true(error.status == Status.UNSUPPORTED, "a residency that streams no matches yet refuses the stream")
        _skipped("search streaming is refused on this machine")
        return
    var stream = index.on(executor).search_stream(RowsView.of(query, 2))
    var arena = Arena(executor, Residency.RAM)
    assert_true(stream.next(1, arena).key(0, 0) == Key(integer=2), "the first pull lands the nearest")
    assert_true(stream.next(1, arena).key(0, 0) == Key(integer=1), "the second resumes to the farther")
    assert_equal(len(stream.next(1, arena).query_keys(0)), 0, "then the stream is drained")


def test_cursor_walks_every_row_once() raises:
    """A cursor pulls keys and their links in batches the caller sizes, until the walk is exhausted."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var cursor = index.cursor()
    var arena = Arena(executor, Residency.RAM)
    var batch = cursor.on(executor).next_links(1, arena)
    assert_equal(len(batch), 1, "the first batch holds one entry")
    assert_true(batch.key(0) == Key(integer=0), "the first key")
    _ = batch.links(0)
    var keys = cursor.next_keys(1, arena)
    assert_true(keys.key(0) == Key(integer=1), "the key column alone")
    var status = Status.SUCCESS
    try:
        _ = keys.links(0)
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "a pull of keys alone has no links to read")
    assert_equal(len(cursor.next_keys(1, arena)), 0, "then the walk is exhausted")


def test_health_audits_every_entry() raises:
    """A small graph is reached whole from its root."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var reachability = index.health()
    assert_equal(Int(reachability.audited), 2, "both entries audited")
    assert_equal(Int(reachability.reachable), 2, "and both reached")


def test_refine_plans_stay_live_until_finished() raises:
    """A refine passed a plan opens it and reports where it stopped, and finishing it reports the whole plan."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var plan = DenseRefinePlan(index, executor)
    var progress = PhaseProgress()
    var opened = index.on(executor).refine(DenseRefineConfig(plan=Pointer(to=plan), phase=Pointer(to=progress)))
    assert_true(plan.handle.address != NULL_ADDRESS, "the first refine opens the plan")
    assert_true(progress.phase == Phase.DONE, "and reports its round ended")
    assert_equal(library.phase_name(progress.phase), "done", "as the engine spells it")
    var status = Status.SUCCESS
    try:
        _ = index.refine_plan_finish(plan)
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "a finish naming no executor is refused")
    var finished = index.deferred(executor).refine_plan_finish(plan)
    var whole = finished.wait()
    assert_equal(Int(whole.reachability.reachable), 2, "the whole plan reaches both entries")
    assert_equal(Int(opened.reachability.audited), 2, "as the round audited them")

    var other = _basis(library)
    var dropped = DenseRefinePlan(index, executor)
    status = Status.SUCCESS
    try:
        _ = other.on(executor).refine(DenseRefineConfig(plan=Pointer(to=dropped)))
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "a plan made over one index opens on no other")
    _ = index.on(executor).refine(DenseRefineConfig(plan=Pointer(to=dropped)))
    var rows = [Float32(1), 1]
    var keys = [Key(integer=2)]
    status = Status.SUCCESS
    try:
        index.on(executor).insert(keys, RowsView.of(rows, 2))
    except error:
        status = error.status
    assert_true(status == Status.CONTENDED, "an open plan keeps the index closed to insertions")
    _ = dropped^
    index.on(executor).insert(keys, RowsView.of(rows, 2))


def test_reshard_gathers_its_sources() raises:
    """A planned gather empties every other source into the target, and its deferred finish reports the whole plan."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var shard = DenseIndex.init_ram(library, DenseOptions(2, DenseMetric.INNER, values_per_key=2))
    shard.reserve(1)
    var rows = [Float32(1), 1]
    var keys = [Key(integer=3)]
    shard.insert(keys, RowsView.of(rows, 2))
    var parts = List[DenseIndex]()
    parts.append(_basis(library))
    parts.append(shard^)
    var shards = Span(parts)
    var plan = DenseReshardPlan(parts, shards[0:1], executor)
    var report = dense_reshard(executor, parts, shards[0:1], DenseReshardConfig(plan=Pointer(to=plan)))
    assert_true(plan.handle.address != NULL_ADDRESS, "a reshard passed a plan opens it")
    assert_equal(Int(parts[0].describe().size), 3, "the shard's entry joined")
    assert_equal(parts[0].count(Key(integer=3)), 1, "under its own key")
    assert_equal(Int(parts[1].describe().size), 0, "and the shard is left empty")
    assert_true(report.changed <= report.reselected, "the closing round changes only what it re-selected")
    var finished = dense_reshard_plan_finish_deferred(executor, plan)
    assert_equal(Int(finished.wait().reachability.audited), 3, "the whole plan reports the gathered target")


def _run_seed() raises -> UInt64:
    """`USEARCH_SEED`, 42 when unset or empty, so a draw reproduces under the seed every suite reports."""
    var text = getenv("USEARCH_SEED")
    return 42 if text == "" else UInt64(atol(text))


def test_reshard_cuts_and_sample_draws() raises:
    """A cut empties the source into its targets, and a sample draws held keys, each placed in 3D."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var arena = Arena(library)
    var shown = List[Key]()
    var places = List[Float32]()
    var focus = List[Key]()
    var draws = index.sample(
        2,
        arena,
        DenseSampleConfig(shown=shown, shown_coordinates=places, focus=focus, seed=_stream_key(_run_seed(), "sample")),
    )
    assert_true(len(draws) <= 2, "no more draws than wanted")
    for key in draws.keys():
        assert_true(key == Key(integer=0) or key == Key(integer=1), "every draw is a held key")
    if len(draws) != 0:
        assert_equal(Int(draws.coordinates().view.columns), 3, "each draw is placed in three dimensions")

    var parts = List[DenseIndex]()
    parts.append(index^)
    for _ in range(2):
        var target = DenseIndex.init_ram(library, DenseOptions(2, DenseMetric.INNER, values_per_key=2))
        target.reserve(2)
        parts.append(target^)
    var shards = Span(parts)
    _ = dense_reshard(
        Executor(library),
        shards[0:1],
        shards[1:3],
        DenseReshardConfig(seed=_stream_key(_run_seed(), "reshard")),
    )
    assert_equal(Int(parts[0].describe().size), 0, "the source is left empty")
    assert_equal(Int(parts[1].describe().size + parts[2].describe().size), 2, "and its entries live in the targets")


def test_mutating_a_view_is_refused_as_read_only() raises:
    """A viewed checkpoint refuses every mutating verb under its own status."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var directory = mkdtemp(prefix="usearch-mojo-")
    var path = directory + "/view.safegraphs"
    index.save(path)
    try:
        _ = DenseIndex.view_ram(library, path)
    except error:
        assert_true(error.status == Status.UNSUPPORTED, "RAM serves no mapping in place yet")
        remove(path)
        rmdir(directory)
        _skipped("mapping a checkpoint in place is refused on this machine")
        return
    var view = DenseIndex.view_ram(library, path)
    assert_equal(Int(view.describe().size), 2, "the view serves what was saved")
    var status = Status.SUCCESS
    try:
        view.clear()
    except error:
        status = error.status
    assert_true(status == Status.READ_ONLY, "clearing a view is refused as read-only")
    remove(path)
    rmdir(directory)


def test_nvme_views_resolve_keys_through_their_key_table() raises:
    """An NVMe view counts keys only through the key table it was opened with."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)
    var directory = mkdtemp(prefix="usearch-mojo-")
    var path = directory + "/nvme.safegraphs"
    index.save(path)
    var drives = Executor.for_nvme(library, threads=1)
    var keyed = DenseIndex.view_nvme(drives, path, key_table_limit=Int.max)
    assert_equal(keyed.on(drives).count(Key(integer=1)), 1, "a keyed view counts a saved key")
    var keyless = DenseIndex.view_nvme(drives, path)
    var status = Status.SUCCESS
    try:
        _ = keyless.on(drives).count(Key(integer=1))
    except error:
        status = error.status
    assert_true(status == Status.UNSUPPORTED, "a keyless view refuses to count")
    remove(path)
    rmdir(directory)


def test_reshards_in_place_and_loads_only_manifests() raises:
    """A recut keeps every entry, and a lone monolith has no manifest a loaded handle could replace."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var parts = List[DenseIndex]()
    parts.append(_basis(library))
    var executor = Executor.for_ram(library, threads=2)
    var recut = dense_reshard_deferred(executor, parts, parts, DenseReshardConfig(ram=RAMOptions(), shard_capacity=8))
    _ = recut.wait()
    assert_equal(Int(parts[0].describe().size), 2, "every entry stays")
    var directory = mkdtemp(prefix="usearch-mojo-")
    var path = directory + "/monolith.safegraphs"
    parts[0].save(path)
    var drives = Executor.for_nvme(library, threads=1)
    var status = Status.SUCCESS
    try:
        _ = DenseIndex.load_nvme(drives, path)
    except error:
        status = error.status
    assert_true(status == Status.UNSUPPORTED, "a lone monolith is refused")
    remove(path)
    rmdir(directory)


def test_scans_find_every_query_itself() raises:
    """A scan scores every entry rather than the ones a walk reaches, so every query finds itself first."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = DenseIndex.init_ram(library, DenseOptions(2))
    index.reserve(3)
    var rows = [Float32(1), 0, Float32(0), 1, Float32(1), 1]
    var keys = [Key(integer=0), Key(integer=1), Key(integer=2)]
    index.insert(keys, RowsView.of(rows, 2))
    var arena = Arena(library)
    var matches = index.search(RowsView.of(rows, 2), 1, arena, DenseSearchConfig(traversal=Traversal.SCAN))
    assert_equal(len(matches), 3, "every row is a query")
    for query in range(3):
        assert_true(matches.key(query, 0) == keys[query], "each query finds itself first")


# endregion Engine

# region Deferred Calls


def test_deferred_calls_wait_until_final() raises:
    """A deferred call reads `DEFERRED` until final, and its wait answers repeatedly."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var query = [Float32(0), 1]
    var arena = Arena(executor, Residency.RAM)
    var call = index.deferred(executor).search(RowsView.of(query, 2), 1, arena)
    assert_true(
        call.status() == Status.DEFERRED or call.status() == Status.SUCCESS,
        "pending or already finished by the pool's thread 0",
    )
    assert_true(call.wait().key(0, 0) == Key(integer=1), "the nearest entry")
    assert_true(call.status() == Status.SUCCESS, "final once waited")
    assert_true(call.wait().key(0, 0) == Key(integer=1), "and the same answer when asked again")


def test_a_later_call_ends_earlier_results() raises:
    """A result reads until a later call takes its arena, after which its accessors raise `CONTENDED`."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var query = [Float32(0), 1]
    var arena = Arena(executor, Residency.RAM)
    var first = index.on(executor).search(RowsView.of(query, 2), 1, arena)
    assert_true(first.key(0, 0) == Key(integer=1), "the latest call's result reads")
    _ = index.on(executor).search(RowsView.of(query, 2), 1, arena)
    var raised = False
    try:
        _ = first.query_keys(0)
    except error:
        raised = error.status == Status.CONTENDED
    assert_true(raised, "an earlier result raises CONTENDED")


def test_deferred_failures_repeat() raises:
    """A deferred call the engine refuses raises the same failure on every wait."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var narrow = [Float32(1), 0, 0]
    var arena = Arena(executor, Residency.RAM)
    var call = index.deferred(executor).search(RowsView.of(narrow, 3), 1, arena)
    for _ in range(2):
        var status = Status.SUCCESS
        try:
            _ = call.wait()
        except error:
            status = error.status
        assert_true(status == Status.SHAPE_MISMATCH, "every wait raises it")
    assert_true(call.status() == Status.SHAPE_MISMATCH, "and the status keeps reporting it")


def test_deferred_refusals_finish_at_submission() raises:
    """A failure the binding catches before crossing is final at once, with no drain."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var rows = [Float32(1), 1]
    var keys = [Key(integer=4), Key(integer=5)]
    var call = index.deferred(executor).insert(keys, RowsView.of(rows, 2))
    assert_true(call.status() == Status.SHAPE_MISMATCH, "two keys never name one row")


struct _Gate(Movable):
    """Holds the call reporting to it at its last progress report until the test releases it, so the
    test meets the call while it still holds its arena; a call run at submission stops waiting after
    a few seconds, since its submitter cannot release it."""

    var entered: Atomic[Int]
    var released: Atomic[Int]

    def __init__(out self):
        self.entered = Atomic[Int](0)
        self.released = Atomic[Int](0)

    def entered_soon(mut self) -> Bool:
        """Whether its call arrived within a few seconds."""
        var deadline = perf_counter_ns() + 3_000_000_000
        while self.entered.load() == 0 and perf_counter_ns() < deadline:
            pass
        return self.entered.load() != 0


def _hold_until_released(completed: Int, total: Int, gate: Pointer[_Gate, MutAnyOrigin]) -> Continuation:
    """Lets the test know at the last report, then waits for it to release the call."""
    if completed != total:
        return Continuation.CONTINUE
    gate[].entered.store(1)
    var deadline = perf_counter_ns() + 3_000_000_000
    while gate[].released.load() == 0 and perf_counter_ns() < deadline:
        pass
    return Continuation.CONTINUE


def test_deferred_results_view_the_callers_arena() raises:
    """A deferred search holds the caller's arena until final, so another call on it is refused meanwhile."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var rows = [Float32(2), 2]
    var keys = [Key(integer=8)]
    var deferred = index.deferred(executor)
    var inserted = deferred.insert(keys, RowsView.of(rows, 2))
    _ = inserted.wait()  # one call holds the executor at a time
    var arena = Arena(executor, Residency.RAM)
    var gate = _Gate()
    var query = [Float32(1), 1]
    var searched = deferred.search(
        RowsView.of(query, 2),
        1,
        arena,
        DenseSearchConfig(progress=ProgressArguments.of[_hold_until_released](Pointer(to=gate), steps=1)),
    )
    assert_true(gate.entered_soon(), "the deferred search reaches its progress handler")
    var status = Status.SUCCESS
    try:
        _ = index.get[DType.float32](Key(integer=0), arena)
    except error:
        status = error.status
    assert_true(status == Status.CONTENDED, "the arena serves the deferred search alone")
    gate.released.store(1)
    assert_true(searched.wait().key(0, 0) == Key(integer=8), "the refused call left the holder's view readable")
    assert_equal(index.count(Key(integer=8)), 1, "and the deferred insertion published")


async def _search_both[
    queries_origin: ImmOrigin, //
](
    east: DenseIndex,
    west: DenseIndex,
    east_executor: Executor,
    west_executor: Executor,
    queries: RowsView[queries_origin],
) raises -> UInt64:
    """Searches two shards at once, each on its own executor and arena, and adds their nearest keys."""
    var east_arena = Arena(east_executor, Residency.RAM)
    var west_arena = Arena(west_executor, Residency.RAM)
    var east_call = east.deferred(east_executor).search(queries, 1, east_arena)
    var west_call = west.deferred(west_executor).search(queries, 1, west_arena)
    _ = await east_call
    ref east_matches = east_call.wait()
    ref west_matches = await west_call
    return east_matches.key(0, 0).as_integer().value() + west_matches.key(0, 0).as_integer().value()


def test_awaited_fan_out_answers_both_shards() raises:
    """Two deferred searches submitted before either is awaited both answer inside one task."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var east = _basis(library)
    var west = DenseIndex.init_ram(library, DenseOptions(2, DenseMetric.INNER))
    var rows = [Float32(1), 0, Float32(0), 1]
    west.insert([Key(integer=10), Key(integer=11)], RowsView.of(rows, 2))
    var east_executor = Executor.for_ram(library, threads=2)
    var west_executor = Executor.for_ram(library, threads=2)
    var query = [Float32(0), 1]
    var both = create_raising_task(_search_both(east, west, east_executor, west_executor, RowsView.of(query, 2)))
    assert_equal(both^.wait(), UInt64(1 + 11), "each shard's nearest entry")


async def _search_once[
    queries_origin: ImmOrigin, //
](index: DenseIndex, executor: Executor, queries: RowsView[queries_origin]) raises -> Int:
    """Awaits one deferred search and answers the status code it failed with, or zero when it succeeded."""
    var arena = Arena(executor, Residency.RAM)
    var call = index.deferred(executor).search(queries, 1, arena)
    try:
        ref matches = await call
        _ = len(matches)
    except error:
        try:
            _ = call.wait()
        except repeated:
            assert_true(repeated.status == error.status)
            return Int(error.status.code)
    return 0


def test_awaited_failures_raise() raises:
    """A failed search raises the same status on `await` and the following `wait()`."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var narrow = [Float32(1), 0, 0]
    var failing = create_raising_task(_search_once(index, executor, RowsView.of(narrow, 3)))
    assert_equal(failing^.wait(), Int(Status.SHAPE_MISMATCH.code), "the refusal reaches the awaiting task")


def test_arenas_outlive_their_reassigned_executor() raises:
    """An arena shares the executor that made it, which outlives a new one taking its variable."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    if not exists("/proc/self/task"):
        _skipped("this system lists no threads")
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var spawned = len(listdir("/proc/self/task"))
    var arena = Arena(executor, Residency.RAM)
    executor = Executor.for_ram(library, threads=2)
    assert_true(len(listdir("/proc/self/task")) > spawned, "the arena keeps the threads of the first executor")
    assert_true(arena.residency() == Residency.RAM, "the arena outlives its executor's variable")
    executor.drain()


# endregion Deferred Calls

# region Linear Algebra


def test_multiplication_reports_every_scored_pair() raises:
    """The sparse product keeps the pairs `wanted` allows, and still counts every pair it scored."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var executor = Executor.for_ram(library, threads=2)
    var index = _basis(library)
    var on = index.on(executor)

    var left = [Float32(1), 0]
    var arena = Arena(executor, Residency.RAM)
    var every = on.multiply(RowsView.of(left, 2), arena)
    assert_equal(len(every.keys()), 2, "both columns are scored")
    assert_equal(len(every.query_keys(0)), 2, "and the one row spans both")

    var cut = on.multiply(RowsView.of(left, 2), arena, DenseMultiplyConfig(wanted=1))
    assert_equal(len(cut.keys()), 1, "one pair kept")
    assert_equal(cut.required, 2, "though both were counted")


def test_late_interaction_scores_over_documents() raises:
    """Two tokens of one query score against the indexed documents, not against each other."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    var index = _basis(library)

    var tokens = [Float32(1), 0, Float32(0), 1]
    var arena = Arena(library)
    var matches = index.maxsim(RowsView.of(tokens, 2), 2, 2, arena)
    assert_equal(matches.queries, 1, "two token rows are one query")
    var bounded = len(matches.query_scores(0))
    assert_equal(bounded, 2, "over two documents")
    var every = index.maxsim(RowsView.of(tokens, 2), 2, 0, arena)
    assert_true(len(every.query_scores(0)) >= bounded, "a zero wanted keeps every scored key")


# endregion Linear Algebra


# region Sequences


def _words(count: Int, stream: Int) raises -> TapeBuilder[DType.uint8]:
    """`count` lowercase words of 8 to 16 letters, from the linear congruential stream `stream` keys."""
    var tape = TapeBuilder[DType.uint8]()
    var state = _stream_key(_run_seed(), "words", UInt64(stream))
    for _ in range(count):
        state = state * 6364136223846793005 + 1442695040888963407
        var letters = List[UInt8]()
        for _ in range(8 + Int((state >> 33) % 9)):
            state = state * 6364136223846793005 + 1442695040888963407
            letters.append(UInt8(97 + Int((state >> 33) % 26)))
        tape.append(Span(letters))
    return tape^


def _lacks(library: Library, metric: SequenceMetric) -> Bool:
    """Announces and answers whether the loaded build left `metric` out."""
    if _compiled(library.sequence_metrics_compiled(), metric.code):
        return False
    _skipped(String("built without ", library.sequence_metric_name(metric), " in USEARCH_SEQUENCE_METRICS"))
    return True


def _lacks(library: Library, metric: ShapesMetric) -> Bool:
    """Announces and answers whether the loaded build left `metric` out."""
    if _compiled(library.shapes_metrics_compiled(), metric.code):
        return False
    _skipped(String("built without ", library.shapes_metric_name(metric), " in USEARCH_SHAPES_METRICS"))
    return True


def _keys(first: Int, count: Int) -> List[Key]:
    """`count` consecutive integer keys from `first`."""
    var keys = List[Key]()
    for key in range(first, first + count):
        keys.append(Key(integer=UInt64(key)))
    return keys^


def _sequences(
    library: Library, executor: Executor, count: Int, first: Int = 0, stream: Int = 0
) raises -> SequenceIndex:
    """A host sequence index holding `count` random words under consecutive keys from `first`."""
    var index = SequenceIndex.init_ram(library)
    if count != 0:
        var tape = _words(count, stream)
        index.on(executor).insert(_keys(first, count), tape.view())
    return index^


def _nucleotide_similarities(same: Int8, near: Int8) -> List[Int8]:
    """Similarities over `ACGT` alone: each base scores `same` against itself, `A` and `G` score `near`
    against each other, and every other pair scores zero."""
    var similarities = List[Int8](length=256 * 256, fill=0)
    for base in [65, 67, 71, 84]:
        similarities[base * 256 + base] = same
    similarities[65 * 256 + 71] = near
    similarities[71 * 256 + 65] = near
    return similarities^


def test_sequence_index_starts_empty_and_keeps_its_metric() raises:
    """A fresh host index is empty, on a CPU class, and reads back the metric it froze, spelled by the engine."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if not _compiled(library.sequence_metrics_compiled(), SequenceMetric.UTF8_CONTAINMENT.code):
        var refused = Status.SUCCESS
        try:
            _ = SequenceIndex.init_ram(library)
        except error:
            refused = error.status
        assert_true(refused == Status.UNSUPPORTED, "a build without the default metric refuses it")
        return
    var index = SequenceIndex.init_ram(library)
    var described = index.describe()
    assert_equal(Int(described.size), 0, "a fresh index is empty")
    assert_true(described.cpu_class != CPUClass.UNKNOWN and described.gpu_class == GPUClass.UNKNOWN, "on a CPU")
    assert_true(described.metadata.metric == SequenceMetric.UTF8_CONTAINMENT, "the frozen metric reads back")
    var spelled = library.sequence_metric_name(SequenceMetric.DNA_OVERLAP)
    assert_true(library.sequence_metric_from_name(spelled) == SequenceMetric.DNA_OVERLAP, "names round-trip")
    var similarities = _nucleotide_similarities(2, 0)
    var costed = SequenceCosts(Span(similarities), 2)
    var status = Status.SUCCESS
    try:
        _ = SequenceIndex.init_ram(library, SequenceOptions(SequenceMetric.UTF8_CONTAINMENT, costed))
    except error:
        status = error.status
    assert_true(status == Status.CONFIG_MISMATCH, "a containment under costs is the engine's refusal")
    var every_cost = Span(similarities)
    var short = SequenceCosts(every_cost[0:256], 2)
    status = Status.SUCCESS
    try:
        _ = SequenceIndex.init_ram(library, SequenceOptions(costs=short))
    except error:
        status = error.status
    assert_true(status == Status.SHAPE_MISMATCH, "a short table, which crosses with no count, is the binding's")


def test_sequence_overlap_finds_a_reverse_complement() raises:
    """A query that is the reverse complement of a read finds that read first, at distance zero."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, SequenceMetric.DNA_OVERLAP):
        return
    var index = SequenceIndex.init_ram(library, SequenceOptions(SequenceMetric.DNA_OVERLAP))
    var reads = TapeBuilder[DType.uint8]()
    reads.append("ACGTTGCAAGGCTTAACCGGTTACGATCGA")
    reads.append("GGCTTAACCGGTTACGATCGATTTGCAGCA")
    reads.append("TTTTTTTTTTTTTTTTTTTTTTTTTTTTTT")
    index.insert(_keys(1, 3), reads.view())
    var query = TapeBuilder[DType.uint8]()
    query.append("TGCTGCAAATCGATCGTAACCGGTTAAGCC")
    var arena = Arena(library)
    var matches = index.search(query.view(), 2, arena)
    assert_true(matches.key(0, 0) == Key(integer=2), "the reverse complement comes first")
    assert_equal(matches.distance(0, 0), 0, "at distance zero")


def test_sequence_alignment_weighs_costs() raises:
    """Under costs placing `A` near `G`, one `A` to `G` substitution ranks above one `A` to `C`."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, SequenceMetric.PROTEIN_ALIGNMENT):
        return
    var similarities = _nucleotide_similarities(4, 3)
    var costs = SequenceCosts(Span(similarities), 4)
    var index = SequenceIndex.init_ram(library, SequenceOptions(SequenceMetric.PROTEIN_ALIGNMENT, costs))
    var entries = TapeBuilder[DType.uint8]()
    entries.append("GCGTTGCAACGT")
    entries.append("CCGTTGCAACGT")
    index.insert(_keys(1, 2), entries.view())
    var query = TapeBuilder[DType.uint8]()
    query.append("ACGTTGCAACGT")
    var arena = Arena(library)
    var matches = index.search(query.view(), 2, arena)
    assert_true(matches.key(0, 0) == Key(integer=1), "the near substitution comes first")
    assert_true(matches.distance(0, 0) < matches.distance(0, 1), "strictly nearer")


def test_sequence_containment_finds_the_holding_text() raises:
    """Containment needs no costs: a query held by one text finds it first, whatever the case."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, SequenceMetric.UTF8_CONTAINMENT):
        return
    var index = SequenceIndex.init_ram(library, SequenceOptions(SequenceMetric.UTF8_CONTAINMENT))
    var texts = TapeBuilder[DType.uint8]()
    texts.append("the quick brown fox jumps over the lazy dog")
    texts.append("a journey of a thousand miles begins with a single step")
    index.insert(_keys(1, 2), texts.view())
    var query = TapeBuilder[DType.uint8]()
    query.append("BROWN FOX jumps")
    var arena = Arena(library)
    var matches = index.search(query.view(), 2, arena)
    assert_true(matches.key(0, 0) == Key(integer=1), "the holding text comes first")


def test_sequence_search_get_and_count() raises:
    """Every text searched for comes back first under its own key at distance zero, and reads back as stored."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, SequenceMetric.UTF8_CONTAINMENT):
        return
    var index = SequenceIndex.init_ram(library, SequenceOptions(SequenceMetric.UTF8_CONTAINMENT))
    var words = TapeBuilder[DType.uint8]()
    words.append("kitten")
    words.append("sitting")
    words.append("mitten")
    index.insert(_keys(1, 3), words.view())
    assert_equal(Int(index.describe().size), 3, "three words stored")

    var query = TapeBuilder[DType.uint8]()
    query.append("sitting")
    var arena = Arena(library)
    var matches = index.search(query.view(), 1, arena)
    assert_true(matches.key(0, 0) == Key(integer=2), "the word finds itself first")
    assert_equal(matches.distance(0, 0), 0, "at distance zero")

    var stats = index.count(Key(integer=2))
    assert_equal(Int(stats.entries), 1, "one entry under the key")
    assert_equal(Int(stats.total_bytes), 7, "seven bytes long")
    var exported = index.get(Key(integer=2), arena)
    assert_equal(len(exported), 1, "one sequence exported")
    assert_equal(String(StringSpan(unsafe_from_utf8=exported[0])), "sitting", "byte for byte")
    assert_equal(len(index.get(Key(integer=9), arena)), 0, "an absent key exports nothing")


def test_sequence_saves_and_loads_a_buffer() raises:
    """A monolith saved into an arena loads back with every entry, and its header reads without loading."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, SequenceMetric.UTF8_CONTAINMENT):
        return
    var executor = Executor.for_ram(library, threads=2)
    var index = _sequences(library, executor, 16)
    var arena = Arena(executor, Residency.RAM)
    var monolith = index.on(executor).save_buffer(arena)
    var frozen = sequence_metadata_read_buffer(executor, monolith.bytes())
    assert_true(frozen.metric == SequenceMetric.UTF8_CONTAINMENT, "the header names the metric")
    var restored = SequenceIndex.load_ram_buffer(executor, monolith.bytes())
    assert_equal(Int(restored.describe().size), 16, "every entry loads back")


def test_sequence_refine_plan_resumes_and_finishes() raises:
    """A stopped round stays live in its plan, the next call ends it, and the plan finishes exactly once."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, SequenceMetric.UTF8_CONTAINMENT):
        return
    var executor = Executor.for_ram(library, threads=2)
    var index = _sequences(library, executor, 32)
    var round = index.on(executor).refine()
    assert_equal(Int(round.reachability.audited), 32, "a round audits every entry")
    assert_true(round.changed <= round.reselected, "and changes only what it re-selected")

    var plan = SequenceRefinePlan(index, executor)
    var progress = PhaseProgress()
    var reports = stack_allocation[1, Int]().unsafe_origin_cast[MutAnyOrigin]()
    reports[unsafe_offset=0] = 0
    var status = Status.SUCCESS
    try:
        _ = index.on(executor).refine(
            SequenceRefineConfig(
                progress=ProgressArguments.of[_stop_at_first_report](reports),
                plan=Pointer(to=plan),
                phase=Pointer(to=progress),
            )
        )
    except error:
        status = error.status
    assert_true(status == Status.CANCELLED, "the handler stops the round")
    assert_true(progress.phase != Phase.DONE, "short of its end")
    _ = index.on(executor).refine(SequenceRefineConfig(plan=Pointer(to=plan), phase=Pointer(to=progress)))
    assert_true(progress.phase == Phase.DONE, "the next call ends it")
    var whole = index.on(executor).refine_plan_finish(plan)
    assert_equal(Int(whole.reachability.audited), 32, "the whole plan reports every entry")
    status = Status.SUCCESS
    try:
        _ = index.on(executor).refine_plan_finish(plan)
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "a finished plan is refused")

    var inline = SequenceRefinePlan(index, executor)
    status = Status.SUCCESS
    try:
        _ = index.refine(SequenceRefineConfig(plan=Pointer(to=inline)))
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "a plan lives on an executor, so the calling thread opens none")


def test_sequence_reshard_gathers_cuts_and_refuses() raises:
    """Sources gather into a target, a source cuts into targets through a plan, and malformed lists move nothing."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, SequenceMetric.UTF8_CONTAINMENT):
        return
    var executor = Executor.for_ram(library, threads=2)
    var parts = List[SequenceIndex]()
    for stream in range(3):
        parts.append(_sequences(library, executor, 16, 16 * stream, stream))
    var shards = Span(parts)
    var report = sequence_reshard(executor, parts, shards[0:1])
    assert_true(report.changed <= report.reselected, "the closing round changes only what it re-selected")
    assert_equal(Int(parts[0].describe().size), 48, "every entry gathers into the target")
    assert_equal(Int(parts[0].count(Key(integer=40)).entries), 1, "under its own key")
    assert_equal(Int(parts[1].describe().size + parts[2].describe().size), 0, "the other sources end empty")

    var cut = List[SequenceIndex]()
    cut.append(_sequences(library, executor, 32))
    cut.append(SequenceIndex.init_ram(library))
    cut.append(SequenceIndex.init_ram(library))
    var cut_shards = Span(cut)
    var plan = SequenceReshardPlan(cut_shards[0:1], cut_shards[1:3], executor)
    var progress = PhaseProgress()
    var reports = stack_allocation[1, Int]().unsafe_origin_cast[MutAnyOrigin]()
    reports[unsafe_offset=0] = 0
    var seed = _stream_key(_run_seed(), "reshard")
    try:
        _ = sequence_reshard(
            executor,
            cut_shards[0:1],
            cut_shards[1:3],
            SequenceReshardConfig(
                seed=seed,
                progress=ProgressArguments.of[_stop_at_first_report](reports),
                plan=Pointer(to=plan),
                phase=Pointer(to=progress),
            ),
        )
    except error:
        assert_true(error.status == Status.CANCELLED, "only the handler stops the cut")
    assert_equal(Int(cut[1].describe().size + cut[2].describe().size), 32, "a stop keeps every entry moved")
    _ = sequence_reshard(
        executor,
        cut_shards[0:1],
        cut_shards[1:3],
        SequenceReshardConfig(plan=Pointer(to=plan), phase=Pointer(to=progress)),
    )
    assert_true(progress.phase == Phase.DONE, "the next call naming the plan ends its rounds")
    var finished = sequence_reshard_plan_finish_deferred(executor, plan)
    _ = finished.wait()
    assert_equal(Int(cut[0].describe().size), 0, "the source is left empty and live")

    var first = _sequences(library, executor, 8)
    var pair = List[SequenceIndex]()
    pair.append(first^)
    pair.append(_sequences(library, executor, 8, 8, 1))
    var status = Status.SUCCESS
    var pair_shards = Span(pair)
    try:
        _ = sequence_reshard(executor, pair_shards[0:1], pair_shards[0:1])
    except error:
        status = error.status
    assert_true(status == Status.UNSUPPORTED, "one index as its only source and target has nothing to recut")
    status = Status.SUCCESS
    try:
        _ = sequence_reshard(executor, pair_shards[0:0], pair_shards[0:1])
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "an empty list is malformed")
    status = Status.SUCCESS
    try:
        _ = sequence_reshard(executor, pair_shards[0:1], pair_shards[1:2])
    except error:
        status = error.status
    assert_true(status == Status.CONFIG_MISMATCH, "a target holding foreign entries mismatches")
    assert_equal(Int(pair[0].describe().size + pair[1].describe().size), 16, "every refusal moves nothing")
    _ = cut^
    _ = parts^


# endregion Sequences

# region Shapes


def _clouds(count: Int, stream: Int) raises -> TapeBuilder[DType.float32, 3]:
    """`count` point clouds of 4 to 12 points in the unit cube, from the linear congruential stream `stream` keys."""
    var tape = TapeBuilder[DType.float32, 3]()
    var state = _stream_key(_run_seed(), "clouds", UInt64(stream))
    for _ in range(count):
        state = state * 6364136223846793005 + 1442695040888963407
        var scalars = List[Float32]()
        for _ in range(3 * (4 + Int((state >> 33) % 9))):
            state = state * 6364136223846793005 + 1442695040888963407
            scalars.append(Float32(Int((state >> 33) % 1000)) / 1000)
        tape.append(Span(scalars))
    return tape^


def _shapes(library: Library, executor: Executor, count: Int, first: Int = 0, stream: Int = 0) raises -> ShapesIndex:
    """A host shape index holding `count` random clouds under consecutive keys from `first`."""
    var index = ShapesIndex.init_ram(library)
    if count != 0:
        var tape = _clouds(count, stream)
        index.on(executor).insert(_keys(first, count), tape.view())
    return index^


def test_shapes_index_starts_empty_and_keeps_its_metric() raises:
    """A fresh host index is empty, on a CPU class, and reads back the kind it froze, spelled by the engine."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if not _compiled(library.shapes_metrics_compiled(), ShapesMetric.CHAMFER.code):
        var refused = Status.SUCCESS
        try:
            _ = ShapesIndex.init_ram(library)
        except error:
            refused = error.status
        assert_true(refused == Status.UNSUPPORTED, "a build without the default metric refuses it")
        return
    var index = ShapesIndex.init_ram(library)
    var described = index.describe()
    assert_equal(Int(described.size), 0, "a fresh index is empty")
    assert_true(described.cpu_class != CPUClass.UNKNOWN and described.gpu_class == GPUClass.UNKNOWN, "on a CPU")
    assert_true(described.metadata.metric == ShapesMetric.CHAMFER, "the frozen score reads back")
    assert_true(described.metadata.quantization == ScalarKind.F32, "over f32 points by default")
    var spelled = library.shapes_metric_name(ShapesMetric.WASSERSTEIN_PROCRUSTES)
    assert_true(library.shapes_metric_from_name(spelled) == ShapesMetric.WASSERSTEIN_PROCRUSTES, "names round-trip")
    var status = Status.SUCCESS
    try:
        _ = ShapesIndex.init_ram(library, ShapesOptions(quantization=ScalarKind.F64))
    except error:
        status = error.status
    assert_true(status == Status.UNSUPPORTED, "storage other than f16 or f32 is the engine's refusal")


def test_shapes_search_get_and_count() raises:
    """Clouds of different point counts share one tape, each finds itself first, and reads back in its pose."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, ShapesMetric.CHAMFER):
        return
    var executor = Executor.for_ram(library, threads=2)
    var clouds = TapeBuilder[DType.float32, 3]()
    for points in [5, 9, 13]:
        var scalars = List[Float32]()
        for scalar in range(3 * points):
            scalars.append(Float32((scalar * 7 + points) % 11) / 11)
        clouds.append(Span(scalars))
    var index = ShapesIndex.init_ram(library)
    index.on(executor).reserve(3, 27)
    index.on(executor).insert(_keys(1, 3), clouds.view())
    var described = index.describe()
    assert_equal(Int(described.size), 3, "three clouds stored")
    assert_equal(Int(described.total_points), 27, "with every point counted")

    var arena = Arena(executor, Residency.RAM)
    var offsets = Span(clouds.offsets)
    var query = TapeView.of[width=3](Span(clouds.elements), offsets[2:4])
    var matches = index.on(executor).search(query, 1, arena)
    assert_true(matches.key(0, 0) == Key(integer=3), "the cloud finds itself first")

    var stats = index.count(Key(integer=3))
    assert_equal(Int(stats.entries), 1, "one entry under the key")
    assert_equal(Int(stats.total_points), 13, "thirteen points")
    var exported = index.on(executor).get[DType.float32](Key(integer=3), arena)
    assert_equal(len(exported), 1, "one cloud exported")
    assert_equal(len(exported[0]), 39, "three scalars per point")
    assert_almost_equal(exported[0][4], clouds.elements[14 * 3 + 4], atol=1e-6, msg="in the pose it was inserted in")
    assert_equal(len(index.get[DType.float32](Key(integer=9), arena)), 0, "an absent key exports nothing")

    var cursor = index.cursor(_keys(2, 1))
    assert_true(
        cursor.on(executor).next_links(8, arena).key(0) == Key(integer=2), "a walk from a start key yields it first"
    )
    var sampled = index.deferred(executor).sample(2, arena)
    assert_true(len(sampled.wait()) <= 2, "a deferred sample draws at most what it wants")


def test_shapes_checkpoints_refine_and_reshard() raises:
    """A monolith round-trips, a stopped round resumes, sources gather, and malformed lists move nothing."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, ShapesMetric.CHAMFER):
        return
    var executor = Executor.for_ram(library, threads=2)
    var index = _shapes(library, executor, 16)
    var arena = Arena(executor, Residency.RAM)
    var monolith = index.on(executor).save_buffer(arena)
    var frozen = shapes_metadata_read_buffer(executor, monolith.bytes())
    assert_true(frozen.metric == ShapesMetric.CHAMFER and frozen.quantization == ScalarKind.F32, "the header")
    var restored = ShapesIndex.load_ram_buffer(executor, monolith.bytes())
    assert_equal(Int(restored.describe().total_points), Int(index.describe().total_points), "every point loads back")

    var plan = ShapesRefinePlan(index, executor)
    var progress = PhaseProgress()
    var reports = stack_allocation[1, Int]().unsafe_origin_cast[MutAnyOrigin]()
    reports[unsafe_offset=0] = 0
    try:
        _ = index.on(executor).refine(
            ShapesRefineConfig(
                progress=ProgressArguments.of[_stop_at_first_report](reports),
                plan=Pointer(to=plan),
                phase=Pointer(to=progress),
            )
        )
    except error:
        assert_true(error.status == Status.CANCELLED, "only the handler stops the round")
    _ = index.on(executor).refine(ShapesRefineConfig(plan=Pointer(to=plan), phase=Pointer(to=progress)))
    assert_true(progress.phase == Phase.DONE, "the next call ends it")
    assert_equal(Int(index.on(executor).refine_plan_finish(plan).reachability.audited), 16, "the plan saw all")

    var parts = List[ShapesIndex]()
    for stream in range(2):
        parts.append(_shapes(library, executor, 8, 8 * stream, stream))
    var shards = Span(parts)
    _ = shapes_reshard(executor, parts, shards[0:1])
    assert_equal(Int(parts[0].describe().size), 16, "every entry gathers into the target")
    assert_equal(Int(parts[1].describe().size), 0, "the other source ends empty")
    var status = Status.SUCCESS
    try:
        _ = shapes_reshard(executor, shards[0:1], shards[0:1])
    except error:
        status = error.status
    assert_true(status == Status.UNSUPPORTED, "one index as its only source and target has nothing to recut")
    status = Status.SUCCESS
    try:
        _ = shapes_reshard(executor, shards[0:0], shards[0:1])
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "an empty list is malformed")
    parts[1].on(executor).insert(_keys(64, 1), _clouds(1, 9).view())
    status = Status.SUCCESS
    try:
        _ = shapes_reshard(executor, shards[0:1], shards[1:2])
    except error:
        status = error.status
    assert_true(status == Status.CONFIG_MISMATCH, "a target holding foreign entries mismatches")
    assert_equal(Int(parts[0].describe().size + parts[1].describe().size), 17, "every refusal moves nothing")


# endregion Shapes

# region Geospatial


def _stops(count: Int, stream: Int) raises -> List[GeospatialObservation]:
    """`count` positions spread over the inhabited latitudes, from the linear congruential stream `stream` keys."""
    var stops = List[GeospatialObservation]()
    var state = _stream_key(_run_seed(), "stops", UInt64(stream))
    for _ in range(count):
        state = state * 6364136223846793005 + 1442695040888963407
        var latitude = Float64(Int((state >> 33) % 120000)) / 1000 - 60
        state = state * 6364136223846793005 + 1442695040888963407
        stops.append(GeospatialObservation(latitude, Float64(Int((state >> 33) % 360000)) / 1000 - 180))
    return stops^


def _places(
    library: Library, executor: Executor, count: Int, first: Int = 0, stream: Int = 0
) raises -> GeospatialIndex:
    """A host geospatial index holding `count` random positions under consecutive keys from `first`."""
    var index = GeospatialIndex.init_ram(library)
    if count != 0:
        index.on(executor).insert(_keys(first, count), _stops(count, stream))
    return index^


def test_geospatial_index_starts_empty_and_refuses_what_it_lacks() raises:
    """A fresh host index is empty on a CPU class; sight lines need a terrain, and a terrain needs its steps."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if library.geospatial_relations_compiled() == 0:
        var refused = Status.SUCCESS
        try:
            _ = GeospatialIndex.init_ram(library)
        except error:
            refused = error.status
        assert_true(refused == Status.UNSUPPORTED, "a build without any relation refuses every index")
        return
    var index = GeospatialIndex.init_ram(library)
    var described = index.describe()
    assert_equal(Int(described.size), 0, "a fresh index is empty")
    assert_true(described.cpu_class != CPUClass.UNKNOWN and described.gpu_class == GPUClass.UNKNOWN, "on a CPU")
    var stops = [GeospatialObservation(48.8566, 2.3522)]
    index.insert(_keys(1, 1), stops)
    var arena = Arena(library)
    var status = Status.SUCCESS
    try:
        _ = index.search(stops, 1, arena, GeospatialSearchConfig(relation=GeospatialRelation.VISIBLE))
    except error:
        status = error.status
    assert_true(status == Status.UNSUPPORTED, "a line of sight over no terrain is refused")

    var heights = [Float32(35), 35, 35, 35]
    status = Status.SUCCESS
    try:
        _ = GeospatialIndex.init_ram(
            library, GeospatialOptions(GeospatialTerrain.of(2, 2, 48.86, 2.35, -0.01, 0.01, Span(heights)))
        )
    except error:
        status = error.status
    assert_true(status == Status.CONFIG_MISMATCH, "a terrain whose rows step north mismatches")
    var refusal = String()
    try:
        _ = GeospatialTerrain.of(2, 3, 48.86, 2.35, 0.01, 0.01, Span(heights))
    except error:
        refusal = String(error)
    assert_equal(refusal, "USearch: shape-mismatch [GeospatialTerrain.of]", "a terrain missing heights is refused")
    var hilly = GeospatialIndex.init_ram(
        library, GeospatialOptions(GeospatialTerrain.of(2, 2, 48.86, 2.35, 0.01, 0.01, Span(heights)))
    )
    hilly.insert(_keys(1, 1), stops)
    if _compiled(library.geospatial_relations_compiled(), GeospatialRelation.VISIBLE.code):
        _ = hilly.search(stops, 1, arena, GeospatialSearchConfig(relation=GeospatialRelation.VISIBLE))


def _lacks_near(library: Library) -> Bool:
    """Announces and answers whether the loaded build left the near relation out."""
    if _compiled(library.geospatial_relations_compiled(), GeospatialRelation.NEAR.code):
        return False
    _skipped("built without near in USEARCH_GEOSPATIAL_RELATIONS")
    return True


def test_geospatial_search_within_get_and_count() raises:
    """An observation finds itself at zero metres, a radius reports only its neighbors, and it reads back rounded."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks_near(library):
        return
    var executor = Executor.for_ram(library, threads=2)
    var stops = [
        GeospatialObservation(48.8566, 2.3522),
        GeospatialObservation(48.8656, 2.3522),
        GeospatialObservation(52.52, 13.405),
    ]
    var index = GeospatialIndex.init_ram(library)
    index.on(executor).reserve(3)
    index.on(executor).insert(_keys(1, 3), stops)
    assert_equal(Int(index.describe().size), 3, "three observations stored")

    var arena = Arena(executor, Residency.RAM)
    var stop_rows = Span(stops)
    var matches = index.on(executor).search(stop_rows[1:2], 1, arena)
    assert_true(matches.key(0, 0) == Key(integer=2), "the observation finds itself first")
    assert_equal(matches.distance(0, 0), 0, "at zero chord metres")

    var nearby = index.on(executor).within(stop_rows[0:1], 2000, arena)
    assert_equal(len(nearby.query_keys(0)), 2, "a kilometre away falls inside two, Berlin does not")
    assert_equal(nearby.written, 2, "and the report counts both")
    var deferred = index.deferred(executor).within(stop_rows[2:3], 2000, arena)
    assert_true(deferred.wait().key(0, 0) == Key(integer=3), "a deferred radius finds Berlin alone")

    assert_equal(Int(index.count(Key(integer=1)).entries), 1, "one observation under the key")
    var exported = index.get(Key(integer=1), arena)
    assert_equal(len(exported), 1, "one observation exported")
    var exported_rows = exported.view()
    assert_almost_equal(exported_rows[0].latitude_degrees, 48.8566, atol=1e-6, msg="within centimetres")
    assert_equal(len(index.get(Key(integer=9), arena)), 0, "an absent key exports nothing")


def test_geospatial_checkpoints_refine_and_reshard() raises:
    """A monolith round-trips, a stopped round resumes, sources gather, and malformed lists move nothing."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if library.geospatial_relations_compiled() == 0:
        _skipped("built without any relation in USEARCH_GEOSPATIAL_RELATIONS")
        return
    var executor = Executor.for_ram(library, threads=2)
    var index = _places(library, executor, 16)
    var arena = Arena(executor, Residency.RAM)
    var monolith = index.on(executor).save_buffer(arena)
    assert_true(Int(geospatial_metadata_read_buffer(executor, monolith.bytes()).connectivity) > 0, "the header")
    var restored = GeospatialIndex.load_ram_buffer(executor, monolith.bytes())
    assert_equal(Int(restored.describe().size), 16, "every entry loads back")

    var plan = GeospatialRefinePlan(index, executor)
    var progress = PhaseProgress()
    var reports = stack_allocation[1, Int]().unsafe_origin_cast[MutAnyOrigin]()
    reports[unsafe_offset=0] = 0
    try:
        _ = index.on(executor).refine(
            GeospatialRefineConfig(
                progress=ProgressArguments.of[_stop_at_first_report](reports),
                plan=Pointer(to=plan),
                phase=Pointer(to=progress),
            )
        )
    except error:
        assert_true(error.status == Status.CANCELLED, "only the handler stops the round")
    _ = index.on(executor).refine(GeospatialRefineConfig(plan=Pointer(to=plan), phase=Pointer(to=progress)))
    assert_true(progress.phase == Phase.DONE, "the next call ends it")
    assert_equal(Int(index.on(executor).refine_plan_finish(plan).reachability.audited), 16, "the plan saw all")

    var parts = List[GeospatialIndex]()
    for stream in range(2):
        parts.append(_places(library, executor, 8, 8 * stream, stream))
    var shards = Span(parts)
    _ = geospatial_reshard(executor, parts, shards[0:1])
    assert_equal(Int(parts[0].describe().size), 16, "every entry gathers into the target")
    assert_equal(Int(parts[1].describe().size), 0, "the other source ends empty")
    var status = Status.SUCCESS
    try:
        _ = geospatial_reshard(executor, shards[0:1], shards[0:1])
    except error:
        status = error.status
    assert_true(status == Status.UNSUPPORTED, "one index as its only source and target has nothing to recut")
    status = Status.SUCCESS
    try:
        _ = geospatial_reshard(executor, shards[0:0], shards[0:1])
    except error:
        status = error.status
    assert_true(status == Status.INVALID_ARGUMENT, "an empty list is malformed")
    parts[1].on(executor).insert(_keys(64, 1), _stops(1, 9))
    status = Status.SUCCESS
    try:
        _ = geospatial_reshard(executor, shards[0:1], shards[1:2])
    except error:
        status = error.status
    assert_true(status == Status.CONFIG_MISMATCH, "a target holding foreign entries mismatches")
    assert_equal(Int(parts[0].describe().size + parts[1].describe().size), 17, "every refusal moves nothing")


# endregion Geospatial

# region Quickstart


def test_readme_quickstart() raises:
    """The sequence, shape and geospatial examples of `mojo/README.md` run line for line."""
    if not _library_is_present():
        _skipped(library_missing_k)
        return
    var library = Library()
    if _lacks(library, SequenceMetric.UTF8_CONTAINMENT) or _lacks(library, ShapesMetric.CHAMFER):
        return
    if _lacks_near(library):
        return
    var arena = Arena(library)

    var sequences = SequenceIndex.init_ram(library, SequenceOptions(SequenceMetric.UTF8_CONTAINMENT))
    var words = TapeBuilder[DType.uint8]()
    for word in ["The quick brown fox", "A lazy dog", "Pack my box"]:
        words.append(word)
    sequences.insert([Key(integer=1), Key(integer=2), Key(integer=3)], words.view())
    var query = TapeBuilder[DType.uint8]()
    query.append("BROWN FOX")
    var matches = sequences.search(query.view(), 1, arena)
    assert_true(matches.key(0, 0) == Key(integer=1), "the holding text")
    assert_true(matches.distance(0, 0) < 1.0 / 32768, "holds every query window, whatever the case")

    var shapes = ShapesIndex.init_ram(library)
    var clouds = TapeBuilder[DType.float32, 3]()
    clouds.append([Float32(0), 0, 0, 1.1, 0, 0])
    clouds.append([Float32(0), 0, 0, 1.5, 0, 0, 0, 1.5, 0])
    shapes.insert([Key(integer=1), Key(integer=2)], clouds.view())
    var probe = TapeBuilder[DType.float32, 3]()
    probe.append([Float32(0), 0, 0, 1, 0, 0])
    assert_true(shapes.search(probe.view(), 1, arena).key(0, 0) == Key(integer=1), "the nearer pair")

    var places = GeospatialIndex.init_ram(library)
    var stops = [
        GeospatialObservation(48.8566, 2.3522),
        GeospatialObservation(48.8656, 2.3522),
        GeospatialObservation(52.52, 13.405),
    ]
    places.insert([Key(integer=1), Key(integer=2), Key(integer=3)], stops)
    var stop_rows = Span(stops)
    var nearby = places.within(stop_rows[0:1], 2000, arena)
    assert_equal(len(nearby.query_keys(0)), 2, "both Paris stops within two kilometres")


# endregion Quickstart


def main() raises:
    var suite = TestSuite()
    suite.test[test_names_round_trip_through_the_library_and_refuse_strangers]()
    suite.test[test_dtype_widths_round_sub_byte_rows_up]()
    suite.test[test_dtypes_follow_their_element_types]()
    suite.test[test_keys_hold_integer_identities]()
    suite.test[test_keys_render_as_dashed_uuids]()
    suite.test[test_text_tape_counts_bytes_across_empty_entries]()
    suite.test[test_empty_placements_derive_defaults]()
    suite.test[test_rows_derive_contiguous_strides]()
    suite.test[test_progress_cancels_a_search]()
    suite.test[test_predicate_filters_keys]()
    suite.test[test_handlers_keep_their_state_alive]()
    suite.test[test_gpu_devices_answer_to_their_names]()
    suite.test[test_caller_thread_executor_drives_every_verb]()
    suite.test[test_nvme_executors_open_the_named_engine]()
    suite.test[test_shapes_the_lengths_cannot_support_are_refused]()
    suite.test[test_telemetry_starts_at_an_untaken_walk]()
    suite.test[test_engine_round_trips_when_present]()
    suite.test[test_width_mismatch_is_refused_by_the_engine]()
    suite.test[test_negative_counts_are_refused]()
    suite.test[test_get_exports_nvfp4_blocks]()
    suite.test[test_get_exports_every_entry_under_a_key]()
    suite.test[test_arena_is_reused_and_results_outlive_the_call]()
    suite.test[test_results_read_in_loops_keep_their_memory]()
    suite.test[test_a_receiver_keeps_a_replaced_executor]()
    suite.test[test_a_replaced_index_outlives_what_was_made_from_it]()
    suite.test[test_gpu_arenas_live_where_their_residency_says]()
    suite.test[test_arena_survives_a_failed_call]()
    suite.test[test_buffers_round_trip_through_the_arena]()
    suite.test[test_search_stream_pulls_in_distance_order]()
    suite.test[test_cursor_walks_every_row_once]()
    suite.test[test_health_audits_every_entry]()
    suite.test[test_refine_plans_stay_live_until_finished]()
    suite.test[test_reshard_gathers_its_sources]()
    suite.test[test_reshard_cuts_and_sample_draws]()
    suite.test[test_mutating_a_view_is_refused_as_read_only]()
    suite.test[test_nvme_views_resolve_keys_through_their_key_table]()
    suite.test[test_reshards_in_place_and_loads_only_manifests]()
    suite.test[test_scans_find_every_query_itself]()
    suite.test[test_deferred_calls_wait_until_final]()
    suite.test[test_a_later_call_ends_earlier_results]()
    suite.test[test_deferred_failures_repeat]()
    suite.test[test_deferred_refusals_finish_at_submission]()
    suite.test[test_deferred_results_view_the_callers_arena]()
    suite.test[test_awaited_fan_out_answers_both_shards]()
    suite.test[test_awaited_failures_raise]()
    suite.test[test_arenas_outlive_their_reassigned_executor]()
    suite.test[test_multiplication_reports_every_scored_pair]()
    suite.test[test_late_interaction_scores_over_documents]()
    suite.test[test_sequence_index_starts_empty_and_keeps_its_metric]()
    suite.test[test_sequence_overlap_finds_a_reverse_complement]()
    suite.test[test_sequence_alignment_weighs_costs]()
    suite.test[test_sequence_containment_finds_the_holding_text]()
    suite.test[test_sequence_search_get_and_count]()
    suite.test[test_sequence_saves_and_loads_a_buffer]()
    suite.test[test_sequence_refine_plan_resumes_and_finishes]()
    suite.test[test_sequence_reshard_gathers_cuts_and_refuses]()
    suite.test[test_shapes_index_starts_empty_and_keeps_its_metric]()
    suite.test[test_shapes_search_get_and_count]()
    suite.test[test_shapes_checkpoints_refine_and_reshard]()
    suite.test[test_geospatial_index_starts_empty_and_refuses_what_it_lacks]()
    suite.test[test_geospatial_search_within_get_and_count]()
    suite.test[test_geospatial_checkpoints_refine_and_reshard]()
    suite.test[test_readme_quickstart]()
    suite^.run()
