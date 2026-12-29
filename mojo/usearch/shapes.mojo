"""Similarity search over 3D point clouds of any size: the index, its receivers, and its cursor.

Molecules, conformers and protein backbones arrive as a `TapeView` of points, every shape's `x`,
`y` and `z` end to end between Apache Arrow offsets that count points, and score under Chamfer,
Hausdorff, Gromov-Wasserstein or Wasserstein-Procrustes, invariant to rotation, reflection,
translation and point order, or under Warping-Procrustes or protein and RNA superposition, which keep
the order and the handedness.

The verbs mirror the dense ones, and so do the receivers: verbs on the index run on the calling
thread, `index.on(executor)` blocks on that executor, and `index.deferred(executor)` submits there
and answers a `Deferred` at once. The reports, the telemetry, the phases and the insert and search
knobs are the dense module's own, since the C interface shares them across every modality.

File: mojo/usearch/shapes.mojo
Author: Ash Vardanian
Date: November 16, 2026
"""

from std.ffi import c_int, c_size_t
from std.memory import ArcPointer, stack_allocation
from std.sys.info import size_of

from usearch.basic import TapeEntries, TapeViewArguments, TapeView, _no_tape
from usearch.dense import (
    DenseBatch,
    DenseCursorInitArguments,
    DenseCursorNextArguments,
    DenseCursorNextOutputs,
    DenseClearArguments,
    DenseDraws,
    DenseHealthArguments,
    DenseInsertConfig,
    DenseReachability,
    DenseRefinePlanFinishArguments,
    DenseRefineReport,
    DenseReshardPlanFinishArguments,
    DenseSampleArguments,
    DenseSampleConfig,
    DenseSampleOutputs,
    DenseSaveArguments,
    DenseSaveBufferArguments,
    DenseSaveBufferOutputs,
    DenseSearchConfig,
    DenseTraversalStats,
    PhaseProgress,
    RefineOptionsArguments,
    _slot,
)
from usearch.library import Library
from usearch.types import (
    Address,
    Arena,
    ArenaHandle,
    ArenaRead,
    BytesView,
    Call,
    CallHead,
    Completion,
    CPUClass,
    Deferred,
    Error,
    Executor,
    GPUClass,
    Key,
    KeyBytes,
    KeysView,
    LoadPath,
    Matches,
    MatchesViewArguments,
    Monolith,
    NULL_ADDRESS,
    NVMEOptions,
    Outcome,
    PlanHandle,
    PredicateArguments,
    ProgressArguments,
    RAMOptions,
    RowsViewArguments,
    ScalarKind,
    Traversal,
    Unwritten,
    Verb,
    VRAMOptions,
    _Opened,
    _Spawned,
    _anchor,
    _block,
    _cross,
    _made_over,
    _opened,
    written_in,
)

# region Configuration


@fieldwise_init
struct ShapesMetric(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """How two shapes compare, with no given correspondence between their points - `usearch_shapes_metric_t`.
    `Library.shapes_metric_name` spells each one as the engine does."""

    var code: c_int
    """The raw `usearch_shapes_metric_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """No kind named - an unset field, refused by every constructor."""
    comptime CHAMFER = Self(1)
    """The mean distance to each point's nearest partner, both directions, halved; the cheapest kind."""
    comptime HAUSDORFF = Self(2)
    """The worst of all nearest-partner distances, both directions, so one stray point decides."""
    comptime GROMOV_WASSERSTEIN = Self(3)
    """Transport over each side's internal geometry: the best ranker, and the costliest."""
    comptime WASSERSTEIN_PROCRUSTES = Self(4)
    """The residual after the best rigid motion and the best matching of the points."""
    comptime WARPING_PROCRUSTES = Self(5)
    """The least residual found by alternating an anchored monotone path with a proper rigid fit."""
    comptime PROTEIN_SUPERPOSITION = Self(6)
    """Ordered C-alpha backbones superposed by proper rotations, scored like TM-score."""
    comptime RNA_SUPERPOSITION = Self(7)
    """Ordered RNA C3' traces, as the protein kind at US-align's RNA scale."""


@fieldwise_init
struct ShapesOptions(ImplicitlyCopyable):
    """The geometry and kind an empty index freezes - what `usearch_shapes_init_ram_t` and
    `usearch_shapes_init_vram_t` share, without the placement each names its own way."""

    var metric: ShapesMetric
    """The kind comparing two shapes."""
    var quantization: ScalarKind
    """The scalar type points are stored in: `F16` or `F32`, any other refused with `UNSUPPORTED`."""
    var points: c_size_t
    """The frozen point count when every entry has one; zero admits any count."""
    var connectivity: c_size_t
    """The connections-per-node bound; zero derives."""
    var values_per_key: c_size_t
    """Upper bound on entries sharing one key; zero is unbounded."""

    def __init__(
        out self,
        metric: ShapesMetric = ShapesMetric.CHAMFER,
        quantization: ScalarKind = ScalarKind.F32,
        points: Int = 0,
        connectivity: Int = 0,
        values_per_key: Int = 0,
    ):
        """Describes an index by its kind and storage, Chamfer over `f32` points unless told otherwise.

        Args:
            metric: The kind the graph is frozen under.
            quantization: The scalar type points are stored in: `F16` or `F32`.
            points: The frozen point count when every entry has one; zero admits any count.
            connectivity: The connections-per-node bound; zero derives.
            values_per_key: Upper bound on entries sharing one key; zero is unbounded.
        """
        self.metric = metric
        self.quantization = quantization
        self.points = c_size_t(points)
        self.connectivity = c_size_t(connectivity)
        self.values_per_key = c_size_t(values_per_key)


@fieldwise_init
struct ShapesMetadata(Defaultable, ImplicitlyCopyable):
    """The geometry and kind a checkpoint froze - `usearch_shapes_metadata_t`, a pure output."""

    var metric: ShapesMetric
    """The kind the checkpoint compares shapes with."""
    var quantization: ScalarKind
    """The scalar type its points are stored in."""
    var points: c_size_t
    """The frozen point count, or zero for any count."""
    var connectivity: c_size_t
    """Connections per node the graph was built with."""

    def __init__(out self):
        """Names no kind, so an unwritten slot reads as an unanswered probe."""
        self.metric = ShapesMetric.UNKNOWN
        self.quantization = ScalarKind.UNKNOWN
        self.points = c_size_t(0)
        self.connectivity = c_size_t(0)


@fieldwise_init
struct ShapesIndexDescription(Defaultable, ImplicitlyCopyable):
    """`usearch_shapes_index_description_t`: a live index's frozen metadata and current counters."""

    var metadata: ShapesMetadata
    """The frozen kind, quantization, points and connectivity, as a checkpoint reports them."""
    var size: c_size_t
    """Stored entries."""
    var capacity: c_size_t
    """Entries hosted without growing again."""
    var total_points: c_size_t
    """Points summed across every stored entry."""
    var memory_usage: c_size_t
    """Bytes the handle holds, point storage included; traversal scratch is the executor's."""
    var cpu_class: CPUClass
    """The CPU class dispatch picked on this machine; `UNKNOWN` for a device index."""
    var gpu_class: GPUClass
    """The GPU class dispatch picked on the index's device; `UNKNOWN` for a host index."""
    var shards_count: c_size_t
    """Live shards."""
    var load_path: LoadPath
    """How the last load from a path read the parts onto the devices."""

    def __init__(out self):
        """Zeroes every field, so an unwritten slot reads as an empty index."""
        self.metadata = ShapesMetadata()
        self.size = c_size_t(0)
        self.capacity = c_size_t(0)
        self.total_points = c_size_t(0)
        self.memory_usage = c_size_t(0)
        self.cpu_class = CPUClass.UNKNOWN
        self.gpu_class = GPUClass.UNKNOWN
        self.shards_count = c_size_t(0)
        self.load_path = LoadPath.NONE


@fieldwise_init
struct ShapesKeyStats(Defaultable, ImplicitlyCopyable):
    """What `count` reports for one key - `usearch_shapes_key_stats_t`."""

    var entries: c_size_t
    """Entries stored under the key; zero means the index holds none."""
    var total_points: c_size_t
    """Points those entries hold together, which sizes a `get`."""
    var largest_points: c_size_t
    """Points of the largest of them."""

    def __init__(out self):
        """Zeroes every count, which is what a failed call leaves."""
        self.entries = c_size_t(0)
        self.total_points = c_size_t(0)
        self.largest_points = c_size_t(0)


struct ShapesRefinePlan[origin: ImmOrigin](Movable):
    """One refine in flight - `usearch_shapes_refine_plan_t`. Binding-only.

    Passed through `ShapesRefineConfig.plan`, it opens on the first refine, stays live past a cancel or the
    end of a round, continues on every later refine, and closes with `refine_plan_finish`. That finish,
    or its release by `usearch_shapes_refine_plan_free`, reopens the index, which admits no insertion and
    no save until then.
    """

    var handle: PlanHandle
    """The opaque handle, and the index and executor every refine naming the plan names."""

    def __init__(out self: ShapesRefinePlan[ImmOrigin(origin_of(index))], ref index: ShapesIndex, executor: Executor):
        """A plan no refine opened yet, which keeps `index` and `executor` alive as long as it is.

        Args:
            index: The index every refine naming the plan runs on.
            executor: The executor every refine naming the plan runs on.
        """
        self.handle = PlanHandle(
            executor,
            executor.shared[].library.symbols().shapes_refine_plan_free,
            [index.shared[].address, executor.shared[].address],
            [index.shared],
        )


struct ShapesReshardPlan[origin: ImmOrigin](Movable):
    """One reshard in flight - `usearch_shapes_reshard_plan_t`, with its own lists of sources and targets.
    Binding-only.

    Passed through `ShapesReshardConfig.plan`, it opens on the first reshard, stays live past a cancel,
    moves what is still pending and continues the rounds on every later one, and closes with
    `shapes_reshard_plan_finish`. That finish, or its release by `usearch_shapes_reshard_plan_free`,
    reopens every index it names, which admit no insertion and no save until then.
    """

    var handle: PlanHandle
    """The opaque handle, and the indexes and executor every reshard naming the plan names."""

    def __init__[
        sources_origin: ImmOrigin, targets_origin: ImmOrigin, //
    ](
        out self: ShapesReshardPlan[ImmOrigin(origin_of(_anchor[sources_origin](), _anchor[targets_origin]()))],
        sources: Span[ShapesIndex, sources_origin],
        targets: Span[ShapesIndex, targets_origin],
        executor: Executor,
    ):
        """A plan no reshard opened yet, keeping `sources`, `targets` and `executor` alive as long as it is.

        Parameters:
            sources_origin: The sources' origin, inferred from the argument.
            targets_origin: The targets' origin, inferred from the argument.

        Args:
            sources: The indexes whose entries its reshards move, each named once.
            targets: The indexes the entries move into, each named once, a source itself or empty.
            executor: The executor every reshard naming the plan runs on.
        """
        self.handle = PlanHandle(
            executor,
            executor.shared[].library.symbols().shapes_reshard_plan_free,
            _made_over(
                [sources[position].shared[].address for position in range(len(sources))],
                executor.shared[].address,
                [targets[position].shared[].address for position in range(len(targets))],
            ),
            [sources[position].shared for position in range(len(sources))]
            + [targets[position].shared for position in range(len(targets))],
        )


# endregion Configuration

# region Configs


struct ShapesRefineConfig[
    progress_origin: MutOrigin = MutUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
    plan_origin: MutOrigin = MutUntrackedOrigin,
    phase_origin: MutOrigin = MutUntrackedOrigin,
    index_origin: ImmOrigin = ImmUntrackedOrigin,
](ImplicitlyCopyable):
    """The knobs of `usearch_shapes_refine_t`; zeroed or absent ones derive what the C interface derives.

    Parameters:
        progress_origin: The passed progress handler's state, inferred where one is passed.
        stats_origin: The passed telemetry slot's origin, inferred where one is passed.
        plan_origin: The passed plan's origin, inferred where one is passed.
        phase_origin: The passed phase slot's origin, inferred where one is passed.
        index_origin: The index the passed plan refines, inferred where one is passed.
    """

    var expansion_factor: Int
    """The breadth of any walk beside the round; zero derives."""
    var memory_limit: Int
    """The bytes a loaded NVMe index holds for the one part it rewrites; zero derives."""
    var progress: ProgressArguments[Self.progress_origin]
    """Hears every phase's units at its barriers; a cancel stops the round at that barrier."""
    var stats: Optional[Pointer[DenseTraversalStats, Self.stats_origin]]
    """Receives this call's traversal telemetry, fully overwritten; absent skips reporting."""
    var plan: Optional[Pointer[ShapesRefinePlan[Self.index_origin], Self.plan_origin]]
    """The plan this call opens or continues; absent runs one round to its end."""
    var phase: Optional[Pointer[PhaseProgress, Self.phase_origin]]
    """Receives where this call stopped; absent skips it."""

    def __init__(
        out self,
        *,
        expansion_factor: Int = 0,
        memory_limit: Int = 0,
        progress: ProgressArguments[Self.progress_origin] = ProgressArguments[Self.progress_origin](),
        stats: Optional[Pointer[DenseTraversalStats, Self.stats_origin]] = Optional[
            Pointer[DenseTraversalStats, Self.stats_origin]
        ](),
        plan: Optional[Pointer[ShapesRefinePlan[Self.index_origin], Self.plan_origin]] = Optional[
            Pointer[ShapesRefinePlan[Self.index_origin], Self.plan_origin]
        ](),
        phase: Optional[Pointer[PhaseProgress, Self.phase_origin]] = Optional[
            Pointer[PhaseProgress, Self.phase_origin]
        ](),
    ):
        """Names only the knobs that differ from the derived ones.

        Args:
            expansion_factor: The breadth of any walk beside the round; zero derives.
            memory_limit: The bytes a loaded NVMe index holds for the one part it rewrites; zero derives.
            progress: Hears every phase's units at its barriers; a cancel stops the round at that barrier.
            stats: Receives this call's traversal telemetry; absent skips reporting.
            plan: The plan this call opens or continues; absent runs one round to its end.
            phase: Receives where this call stopped; absent skips it.
        """
        self.expansion_factor = expansion_factor
        self.memory_limit = memory_limit
        self.progress = progress
        self.stats = stats
        self.plan = plan
        self.phase = phase


struct ShapesReshardConfig[
    progress_origin: MutOrigin = MutUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
    plan_origin: MutOrigin = MutUntrackedOrigin,
    phase_origin: MutOrigin = MutUntrackedOrigin,
    indexes_origin: ImmOrigin = ImmUntrackedOrigin,
](ImplicitlyCopyable):
    """The knobs of `usearch_shapes_reshard_t`; zeroed or absent ones derive what the C interface derives.

    Parameters:
        progress_origin: The passed progress handler's state, inferred where one is passed.
        stats_origin: The passed telemetry slot's origin, inferred where one is passed.
        plan_origin: The passed plan's origin, inferred where one is passed.
        phase_origin: The passed phase slot's origin, inferred where one is passed.
        indexes_origin: The sources and targets the passed plan holds, inferred where one is passed.
    """

    var expansion_factor: Int
    """The breadth of any walk beside the closing rounds; zero derives."""
    var memory_limit: Int
    """The bytes a loaded NVMe index holds for the one part it rewrites; zero derives."""
    var seed: UInt64
    """Picks the part roots of a source cut among several targets; equal seeds cut equally."""
    var progress: ProgressArguments[Self.progress_origin]
    """Hears the closing rounds' phases at their barriers; a cancel stops them, never a move."""
    var stats: Optional[Pointer[DenseTraversalStats, Self.stats_origin]]
    """Receives this call's traversal telemetry, fully overwritten; absent skips reporting."""
    var plan: Optional[Pointer[ShapesReshardPlan[Self.indexes_origin], Self.plan_origin]]
    """The plan this call opens or continues; absent moves and runs to the end."""
    var phase: Optional[Pointer[PhaseProgress, Self.phase_origin]]
    """Receives where this call stopped; absent skips it."""

    def __init__(
        out self,
        *,
        expansion_factor: Int = 0,
        memory_limit: Int = 0,
        seed: UInt64 = 0,
        progress: ProgressArguments[Self.progress_origin] = ProgressArguments[Self.progress_origin](),
        stats: Optional[Pointer[DenseTraversalStats, Self.stats_origin]] = Optional[
            Pointer[DenseTraversalStats, Self.stats_origin]
        ](),
        plan: Optional[Pointer[ShapesReshardPlan[Self.indexes_origin], Self.plan_origin]] = Optional[
            Pointer[ShapesReshardPlan[Self.indexes_origin], Self.plan_origin]
        ](),
        phase: Optional[Pointer[PhaseProgress, Self.phase_origin]] = Optional[
            Pointer[PhaseProgress, Self.phase_origin]
        ](),
    ):
        """Names only the knobs that differ from the derived ones.

        Args:
            expansion_factor: The breadth of any walk beside the closing rounds; zero derives.
            memory_limit: The bytes a loaded NVMe index holds for the one part it rewrites; zero derives.
            seed: Picks the part roots of a source cut among several targets.
            progress: Hears the closing rounds' phases at their barriers; a cancel stops them, never a move.
            stats: Receives this call's traversal telemetry; absent skips reporting.
            plan: The plan this call opens or continues; absent moves and runs to the end.
            phase: Receives where this call stopped; absent skips it.
        """
        self.expansion_factor = expansion_factor
        self.memory_limit = memory_limit
        self.seed = seed
        self.progress = progress
        self.stats = stats
        self.plan = plan
        self.phase = phase


# endregion Configs

# region Arguments


@fieldwise_init
struct ShapesInitRAMArguments(ImplicitlyCopyable):
    """`usearch_shapes_init_ram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var metric: ShapesMetric
    var quantization: ScalarKind
    var points: c_size_t
    var connectivity: c_size_t
    var values_per_key: c_size_t
    var ram: RAMOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var shard_capacity: c_size_t
    var memory_limit: c_size_t


@fieldwise_init
struct ShapesInitVRAMArguments(ImplicitlyCopyable):
    """`usearch_shapes_init_vram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var metric: ShapesMetric
    var quantization: ScalarKind
    var points: c_size_t
    var connectivity: c_size_t
    var values_per_key: c_size_t
    var vram: VRAMOptions[ImmUntrackedOrigin]
    var gpu_class_ceiling: GPUClass
    var shard_capacity: c_size_t


@fieldwise_init
struct ShapesLoadRAMArguments(ImplicitlyCopyable):
    """`usearch_shapes_load_ram_t`, and `usearch_shapes_load_ram_buffer_t` with `source` a buffer."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var source: BytesView[ImmUntrackedOrigin]
    var ram: RAMOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var shard_capacity: c_size_t
    var memory_limit: c_size_t
    var connectivity: c_size_t
    var values_per_key: c_size_t
    var progress: ProgressArguments[MutUntrackedOrigin]


@fieldwise_init
struct ShapesLoadVRAMArguments(ImplicitlyCopyable):
    """`usearch_shapes_load_vram_t`, and `usearch_shapes_load_vram_buffer_t` with `source` a buffer."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var source: BytesView[ImmUntrackedOrigin]
    var vram: VRAMOptions[ImmUntrackedOrigin]
    var gpu_class_ceiling: GPUClass
    var shard_capacity: c_size_t
    var connectivity: c_size_t
    var values_per_key: c_size_t
    var progress: ProgressArguments[MutUntrackedOrigin]


@fieldwise_init
struct ShapesViewRAMArguments(ImplicitlyCopyable):
    """`usearch_shapes_view_ram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var path: BytesView[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass


@fieldwise_init
struct ShapesViewNVMEArguments(ImplicitlyCopyable):
    """`usearch_shapes_view_nvme_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var path: BytesView[ImmUntrackedOrigin]
    var nvme: NVMEOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var key_table_limit: c_size_t


@fieldwise_init
struct ShapesReserveArguments(ImplicitlyCopyable):
    """`usearch_shapes_reserve_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var entries: c_size_t
    var points: c_size_t


@fieldwise_init
struct ShapesDescribeArguments(ImplicitlyCopyable):
    """`usearch_shapes_describe_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var description: Pointer[ShapesIndexDescription, MutUntrackedOrigin]


@fieldwise_init
struct ShapesInsertArguments(ImplicitlyCopyable):
    """`usearch_shapes_insert_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var count: c_size_t
    var keys: KeysView[ImmUntrackedOrigin]
    var shapes: TapeViewArguments
    var expansion_factor: c_size_t
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]


@fieldwise_init
struct ShapesRefineArguments(ImplicitlyCopyable):
    """`usearch_shapes_refine_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var report: Pointer[DenseRefineReport, MutUntrackedOrigin]
    var refine: RefineOptionsArguments
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]
    var plan: Optional[Pointer[Address, MutUntrackedOrigin]]
    var phase: Optional[Pointer[PhaseProgress, MutUntrackedOrigin]]


@fieldwise_init
struct ShapesSearchArguments(ImplicitlyCopyable):
    """`usearch_shapes_search_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var count: c_size_t
    var queries: TapeViewArguments
    var matches: Pointer[MatchesViewArguments, MutUntrackedOrigin]
    var arena: Address
    var wanted: c_size_t
    var expansion_factor: c_size_t
    var traversal: Traversal
    var predicate: PredicateArguments[ImmUntrackedOrigin]
    var hints: Optional[Pointer[MatchesViewArguments, ImmUntrackedOrigin]]
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]


@fieldwise_init
struct ShapesCountArguments(ImplicitlyCopyable):
    """`usearch_shapes_count_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var key: KeyBytes
    var key_stats: Pointer[ShapesKeyStats, MutUntrackedOrigin]


@fieldwise_init
struct ShapesGetArguments(ImplicitlyCopyable):
    """`usearch_shapes_get_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var key: KeyBytes
    var shapes: Pointer[TapeViewArguments, MutUntrackedOrigin]
    var written: Pointer[c_size_t, MutUntrackedOrigin]
    var arena: Address
    var outputs_scalar: ScalarKind


@fieldwise_init
struct ShapesReshardArguments(ImplicitlyCopyable):
    """`usearch_shapes_reshard_t`."""

    var sources_count: c_size_t
    var sources: Pointer[Address, ImmUntrackedOrigin]
    var targets_count: c_size_t
    var targets: Pointer[Address, ImmUntrackedOrigin]
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var report: Pointer[DenseRefineReport, MutUntrackedOrigin]
    var refine: RefineOptionsArguments
    var seed: UInt64
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]
    var plan: Optional[Pointer[Address, MutUntrackedOrigin]]
    var phase: Optional[Pointer[PhaseProgress, MutUntrackedOrigin]]


@fieldwise_init
struct ShapesMetadataReadArguments(ImplicitlyCopyable):
    """`usearch_shapes_metadata_read_t`, and `usearch_shapes_metadata_read_buffer_t` with `source` a
    buffer."""

    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var source: BytesView[ImmUntrackedOrigin]
    var metadata: Pointer[ShapesMetadata, MutUntrackedOrigin]


comptime ShapesInitRAM = Verb[ShapesInitRAMArguments]
comptime ShapesInitVRAM = Verb[ShapesInitVRAMArguments]
comptime ShapesLoadRAM = Verb[ShapesLoadRAMArguments]
comptime ShapesLoadVRAM = Verb[ShapesLoadVRAMArguments]
comptime ShapesViewRAM = Verb[ShapesViewRAMArguments]
comptime ShapesViewNVME = Verb[ShapesViewNVMEArguments]
comptime ShapesReserve = Verb[ShapesReserveArguments]
comptime ShapesClear = Verb[DenseClearArguments]
comptime ShapesDescribe = Verb[ShapesDescribeArguments]
comptime ShapesInsert = Verb[ShapesInsertArguments]
comptime ShapesRefine = Verb[ShapesRefineArguments]
comptime ShapesRefinePlanFinish = Verb[DenseRefinePlanFinishArguments]
comptime ShapesHealth = Verb[DenseHealthArguments]
comptime ShapesReshard = Verb[ShapesReshardArguments]
comptime ShapesReshardPlanFinish = Verb[DenseReshardPlanFinishArguments]
comptime ShapesSample = Verb[DenseSampleArguments]
comptime ShapesSearch = Verb[ShapesSearchArguments]
comptime ShapesCount = Verb[ShapesCountArguments]
comptime ShapesGet = Verb[ShapesGetArguments]
comptime ShapesCursorInit = Verb[DenseCursorInitArguments]
comptime ShapesCursorNext = Verb[DenseCursorNextArguments]
comptime ShapesSave = Verb[DenseSaveArguments]
comptime ShapesSaveBuffer = Verb[DenseSaveBufferArguments]
comptime ShapesMetadataRead = Verb[ShapesMetadataReadArguments]


# endregion Arguments

# region Calls


@fieldwise_init
struct _ShapesReserveCall(Call):
    """The crossing of `usearch_shapes_reserve`."""

    comptime Arguments = ShapesReserveArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_shapes_reserve"
    var entries: Int
    var points: Int

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_reserve

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.entries),
            c_size_t(self.points),
        }

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _ShapesClearCall(Call):
    """The crossing of `usearch_shapes_clear`."""

    comptime Arguments = DenseClearArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_shapes_clear"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_clear

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion}

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _ShapesDescribeCall(Call):
    """The crossing of `usearch_shapes_describe`."""

    comptime Arguments = ShapesDescribeArguments
    comptime Outputs = ShapesIndexDescription
    comptime Result = ShapesIndexDescription
    comptime symbol: StaticString = "usearch_shapes_describe"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_describe

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, outputs}

    def conclude(deinit self, outputs: ShapesIndexDescription, viewing: ArenaRead) -> ShapesIndexDescription:
        return outputs


@fieldwise_init
struct _ShapesCountCall(Call):
    """The crossing of `usearch_shapes_count`."""

    comptime Arguments = ShapesCountArguments
    comptime Outputs = ShapesKeyStats
    comptime Result = ShapesKeyStats
    comptime symbol: StaticString = "usearch_shapes_count"
    var key: Key

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_count

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, KeyBytes.of(self.key), outputs}

    def conclude(deinit self, outputs: ShapesKeyStats, viewing: ArenaRead) -> ShapesKeyStats:
        return outputs


@fieldwise_init
struct ShapesGetOutputs(Defaultable, ImplicitlyCopyable):
    """What `usearch_shapes_get` writes through its pointers."""

    var shapes: TapeViewArguments
    var written: c_size_t

    def __init__(out self):
        """Nothing exported."""
        self.shapes = _no_tape()
        self.written = c_size_t(0)


@fieldwise_init
struct _ShapesGetCall[dtype: DType, kind: ScalarKind, origin: ImmOrigin](Call):
    """The crossing of `usearch_shapes_get`, which uses the arena its tape lands in."""

    comptime Arguments = ShapesGetArguments
    comptime Outputs = ShapesGetOutputs
    comptime Result = TapeEntries[Self.dtype, Self.origin, 3]
    comptime symbol: StaticString = "usearch_shapes_get"
    var key: Key
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_get

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            KeyBytes.of(self.key),
            Pointer(to=outputs[].shapes),
            Pointer(to=outputs[].written),
            self.arena.address,
            Self.kind,
        }

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: ShapesGetOutputs, viewing: ArenaRead) -> Self.Result:
        return {outputs.shapes, Int(outputs.written), viewing}


@fieldwise_init
struct _ShapesInsertCall(Call):
    """The crossing of `usearch_shapes_insert`."""

    comptime Arguments = ShapesInsertArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_shapes_insert"
    var keys: KeysView[ImmUntrackedOrigin]
    var keys_count: Int
    var shapes: TapeViewArguments
    var count: Int
    var expansion_factor: Int
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_insert

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.count),
            self.keys,
            self.shapes,
            c_size_t(self.expansion_factor),
            self.progress,
            self.stats,
        }

    def lengths_agree(self) -> Bool:
        return self.keys_count == self.count

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _ShapesRefineCall(Call):
    """The crossing of `usearch_shapes_refine`."""

    comptime Arguments = ShapesRefineArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_shapes_refine"
    var refine: RefineOptionsArguments
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]
    var plan: Optional[Pointer[PlanHandle, MutUntrackedOrigin]]
    var phase: Optional[Pointer[PhaseProgress, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_refine

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            outputs,
            self.refine,
            self.progress,
            self.stats,
            _opened(self.plan),
            self.phase,
        }

    def continues(self, head: CallHead) -> Bool:
        return not self.plan or self.plan.value()[].made_over == [head.index, head.executor]

    def conclude(deinit self, outputs: DenseRefineReport, viewing: ArenaRead) -> DenseRefineReport:
        return outputs


@fieldwise_init
struct _ShapesRefinePlanFinishCall(Call):
    """The crossing of `usearch_shapes_refine_plan_finish`."""

    comptime Arguments = DenseRefinePlanFinishArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_shapes_refine_plan_finish"
    var plan: Address

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_refine_plan_finish

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, self.plan, outputs}

    def conclude(deinit self, outputs: DenseRefineReport, viewing: ArenaRead) -> DenseRefineReport:
        return outputs


@fieldwise_init
struct _ShapesHealthCall(Call):
    """The crossing of `usearch_shapes_health`."""

    comptime Arguments = DenseHealthArguments
    comptime Outputs = DenseReachability
    comptime Result = DenseReachability
    comptime symbol: StaticString = "usearch_shapes_health"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_health

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, outputs}

    def conclude(deinit self, outputs: DenseReachability, viewing: ArenaRead) -> DenseReachability:
        return outputs


struct _ShapesReshardCall(Call):
    """The crossing of `usearch_shapes_reshard`, which keeps the handle lists on the heap until the
    call is final."""

    comptime Arguments = ShapesReshardArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_shapes_reshard"
    var sources: List[Address]
    var targets: List[Address]
    var refine: RefineOptionsArguments
    var seed: UInt64
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]
    var plan: Optional[Pointer[PlanHandle, MutUntrackedOrigin]]
    var phase: Optional[Pointer[PhaseProgress, MutUntrackedOrigin]]

    def __init__[
        sources_origin: ImmOrigin, targets_origin: ImmOrigin
    ](
        out self,
        sources: Span[ShapesIndex, sources_origin],
        targets: Span[ShapesIndex, targets_origin],
        config: ShapesReshardConfig[...],
    ):
        self.sources = [sources[position].shared[].address for position in range(len(sources))]
        self.targets = [targets[position].shared[].address for position in range(len(targets))]
        self.refine = RefineOptionsArguments(c_size_t(config.expansion_factor), c_size_t(config.memory_limit))
        self.seed = config.seed
        self.progress = config.progress.arguments()
        self.stats = _slot(config.stats)
        self.plan = _slot(Optional(Pointer(to=config.plan.value()[].handle))) if config.plan else None
        self.phase = _slot(config.phase)

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_reshard

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            c_size_t(len(self.sources)),
            self.sources.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
            c_size_t(len(self.targets)),
            self.targets.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
            head.executor,
            head.outcome,
            head.completion,
            outputs,
            self.refine,
            self.seed,
            self.progress,
            self.stats,
            _opened(self.plan),
            self.phase,
        }

    def continues(self, head: CallHead) -> Bool:
        return not self.plan or self.plan.value()[].made_over == _made_over(self.sources, head.executor, self.targets)

    def conclude(deinit self, outputs: DenseRefineReport, viewing: ArenaRead) -> DenseRefineReport:
        return outputs


@fieldwise_init
struct _ShapesReshardPlanFinishCall(Call):
    """The crossing of `usearch_shapes_reshard_plan_finish`."""

    comptime Arguments = DenseReshardPlanFinishArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_shapes_reshard_plan_finish"
    var plan: Address

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_reshard_plan_finish

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.executor, head.outcome, head.completion, self.plan, outputs}

    def conclude(deinit self, outputs: DenseRefineReport, viewing: ArenaRead) -> DenseRefineReport:
        return outputs


@fieldwise_init
struct _ShapesSampleCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_shapes_sample`, which uses the arena its draws are written in."""

    comptime Arguments = DenseSampleArguments
    comptime Outputs = DenseSampleOutputs
    comptime Result = DenseDraws[Self.origin]
    comptime symbol: StaticString = "usearch_shapes_sample"
    var shown: KeysView[ImmUntrackedOrigin]
    var shown_count: Int
    var shown_coordinates: RowsViewArguments
    var shown_coordinates_count: Int
    var focus: KeysView[ImmUntrackedOrigin]
    var focus_count: Int
    var wanted: Int
    var seed: UInt64
    var progress: ProgressArguments[MutUntrackedOrigin]
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_sample

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.shown_count),
            self.shown,
            self.shown_coordinates,
            c_size_t(self.focus_count),
            self.focus,
            Pointer(to=outputs[].keys),
            Pointer(to=outputs[].entry_ordinals),
            Pointer(to=outputs[].parents),
            Pointer(to=outputs[].coordinates),
            Pointer(to=outputs[].written),
            self.arena.address,
            c_size_t(self.wanted),
            self.seed,
            c_size_t(0),
            self.progress,
            None,
        }

    def lengths_agree(self) -> Bool:
        return self.shown_coordinates_count == 3 * self.shown_count

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: DenseSampleOutputs, viewing: ArenaRead) -> Self.Result:
        return {outputs, viewing}


@fieldwise_init
struct _ShapesSearchCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_shapes_search`, which uses the arena its matches land in."""

    comptime Arguments = ShapesSearchArguments
    comptime Outputs = MatchesViewArguments
    comptime Result = Matches[Self.origin]
    comptime symbol: StaticString = "usearch_shapes_search"
    var queries: TapeViewArguments
    var count: Int
    var wanted: Int
    var arena: ArenaHandle
    var expansion_factor: Int
    var traversal: Traversal
    var predicate: PredicateArguments[ImmUntrackedOrigin]
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_search

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.count),
            self.queries,
            outputs,
            self.arena.address,
            c_size_t(self.wanted),
            c_size_t(self.expansion_factor),
            self.traversal,
            self.predicate,
            None,
            self.progress,
            self.stats,
        }

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: MatchesViewArguments, viewing: ArenaRead) -> Self.Result:
        return {outputs, self.count, viewing}


@fieldwise_init
struct _ShapesSaveCall(Call):
    """The crossing of `usearch_shapes_save`."""

    comptime Arguments = DenseSaveArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_shapes_save"
    var path: BytesView[ImmUntrackedOrigin]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_save

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, self.path, ProgressArguments()}

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _ShapesSaveBufferCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_shapes_save_buffer`, which uses the arena the monolith lands in."""

    comptime Arguments = DenseSaveBufferArguments
    comptime Outputs = DenseSaveBufferOutputs
    comptime Result = Monolith[Self.origin]
    comptime symbol: StaticString = "usearch_shapes_save_buffer"
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_save_buffer

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            outputs,
            self.arena.address,
            ProgressArguments(),
        }

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: DenseSaveBufferOutputs, viewing: ArenaRead) -> Self.Result:
        return {outputs.data, Int(outputs.length), viewing}


@fieldwise_init
struct _ShapesCursorNextCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_shapes_cursor_next`, which uses the arena its batch lands in."""

    comptime Arguments = DenseCursorNextArguments
    comptime Outputs = DenseCursorNextOutputs
    comptime Result = DenseBatch[Self.origin]
    comptime symbol: StaticString = "usearch_shapes_cursor_next"
    var cursor: Address
    var links: Bool
    var wanted: Int
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().shapes_cursor_next

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            self.cursor,
            Pointer(to=outputs[].keys),
            Optional(Pointer(to=outputs[].links)) if self.links else None,
            Pointer(to=outputs[].written),
            self.arena.address,
            c_size_t(self.wanted),
        }

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: DenseCursorNextOutputs, viewing: ArenaRead) -> Self.Result:
        return {outputs.keys, self.links, outputs.links, Int(outputs.written), viewing}


# endregion Calls

# region Index


struct ShapesIndex(Movable, ShapesVerbs):
    """A shape index, released when it goes out of scope.

    Insertions and searches overlap freely on a host handle, as on a dense one. Verbs called on the
    index run on the calling thread; `index.on(executor)` runs the same verbs blocking on an
    executor, and `index.deferred(executor)` submits them there.
    """

    var shared: ArcPointer[_Opened]
    """The `usearch_shapes_index_t` and its engine, refcounted so the last holder frees the index."""

    # region Lifetime

    def __init__(out self, *, library: Library, address: Address):
        """Adopts a handle the engine just created.

        Args:
            library: The loaded engine the handle was created through, and is freed through.
            address: A `usearch_shapes_index_t` whose lifetime this index takes over.
        """
        self.shared = ArcPointer(_Opened(library, address, library.symbols().shapes_free))

    @staticmethod
    def init_ram[
        ram_origin: ImmOrigin, //
    ](
        library: Library,
        options: ShapesOptions = ShapesOptions(),
        ram: RAMOptions[ram_origin] = RAMOptions(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Initializes an empty, mutable index in host memory. Calls `usearch_shapes_init_ram`.

        Parameters:
            ram_origin: The placement's viewed domain array, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            options: The kind, storage and frozen point count; read only during this call.
            ram: The memory domains to place one shard on apiece.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index.

        Raises:
            `Error` with `UNSUPPORTED` for a quantization other than `F16` or `F32`.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ShapesInitRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                options.metric,
                options.quantization,
                options.points,
                options.connectivity,
                options.values_per_key,
                ram.arguments(),
                cpu_class_ceiling,
                c_size_t(shard_capacity),
                c_size_t(0),
            ),
            library.symbols().shapes_init_ram,
        )
        library._check(written_in(outcome), "usearch_shapes_init_ram")
        return Self(library=library, address=written_in(created))

    @staticmethod
    def init_vram[
        vram_origin: ImmOrigin, //
    ](
        library: Library,
        options: ShapesOptions = ShapesOptions(),
        vram: VRAMOptions[vram_origin] = VRAMOptions(),
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Initializes an empty, mutable index in device memory. Calls `usearch_shapes_init_vram`.

        Parameters:
            vram_origin: The placement's viewed device array, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            options: The kind, storage and frozen point count; read only during this call.
            vram: The device to place the index on.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index.

        Raises:
            `Error` with `UNSUPPORTED` if no device can be
            selected or claimed.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ShapesInitVRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                options.metric,
                options.quantization,
                options.points,
                options.connectivity,
                options.values_per_key,
                vram.arguments(),
                gpu_class_ceiling,
                c_size_t(shard_capacity),
            ),
            library.symbols().shapes_init_vram,
        )
        library._check(written_in(outcome), "usearch_shapes_init_vram")
        return Self(library=library, address=written_in(created))

    @staticmethod
    def load_ram[
        path_origin: ImmOrigin, ram_origin: ImmOrigin, //
    ](
        executor: Executor,
        path: StringSpan[path_origin],
        ram: RAMOptions[ram_origin] = RAMOptions(),
        values_per_key: Int = 0,
        connectivity: Int = 0,
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a checkpoint into a new, mutable index in host memory. Calls `usearch_shapes_load_ram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            ram_origin: The placement's viewed domain array, inferred from the argument.

        Args:
            executor: The executor the read fans out over; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            ram: The memory domains to place the parts on.
            values_per_key: Upper bound on entries sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the checkpoint cannot be read or decoded.
        """
        return Self._load_ram(
            executor,
            executor.shared[].library.symbols().shapes_load_ram,
            BytesView.of(path).arguments(),
            ram.arguments(),
            values_per_key,
            connectivity,
            cpu_class_ceiling,
            shard_capacity,
            "usearch_shapes_load_ram",
        )

    @staticmethod
    def load_ram_buffer[
        buffer_origin: ImmOrigin, ram_origin: ImmOrigin, //
    ](
        executor: Executor,
        buffer: Span[UInt8, buffer_origin],
        ram: RAMOptions[ram_origin] = RAMOptions(),
        values_per_key: Int = 0,
        connectivity: Int = 0,
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a monolith from a memory buffer into a new, mutable index in host memory.
        Calls `usearch_shapes_load_ram_buffer`.

        Parameters:
            buffer_origin: The source bytes' origin, inferred from the argument.
            ram_origin: The placement's viewed domain array, inferred from the argument.

        Args:
            executor: The executor the copy fans out over; it also supplies its queues.
            buffer: Source holding one serialized monolith.
            ram: The memory domains to place shards on; the monolith lands whole on the first.
            values_per_key: Upper bound on entries sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the bytes cannot be decoded.
        """
        return Self._load_ram(
            executor,
            executor.shared[].library.symbols().shapes_load_ram_buffer,
            BytesView.of(buffer).arguments(),
            ram.arguments(),
            values_per_key,
            connectivity,
            cpu_class_ceiling,
            shard_capacity,
            "usearch_shapes_load_ram_buffer",
        )

    @staticmethod
    def _load_ram(
        executor: Executor,
        verb: ShapesLoadRAM,
        source: BytesView[ImmUntrackedOrigin],
        ram: RAMOptions[ImmUntrackedOrigin],
        values_per_key: Int,
        connectivity: Int,
        cpu_class_ceiling: CPUClass,
        shard_capacity: Int,
        detail: StaticString,
    ) raises Error -> Self:
        """The path and buffer forms share one argument layout, differing only in the verb."""
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ShapesLoadRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                executor.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.BLOCKING,
                source,
                ram,
                cpu_class_ceiling,
                c_size_t(shard_capacity),
                c_size_t(0),
                c_size_t(connectivity),
                c_size_t(values_per_key),
                ProgressArguments(),
            ),
            verb,
        )
        executor.shared[].library._check(written_in(outcome), detail)
        return Self(library=executor.shared[].library, address=written_in(created))

    @staticmethod
    def load_vram[
        path_origin: ImmOrigin, vram_origin: ImmOrigin, //
    ](
        executor: Executor,
        path: StringSpan[path_origin],
        vram: VRAMOptions[vram_origin] = VRAMOptions(),
        values_per_key: Int = 0,
        connectivity: Int = 0,
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a checkpoint into a new, mutable index in device memory. Calls `usearch_shapes_load_vram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            vram_origin: The placement's viewed device array, inferred from the argument.

        Args:
            executor: The executor the upload runs on; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            vram: The device to place the index on.
            values_per_key: Upper bound on entries sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the checkpoint cannot be read, or a device cannot hold it.
        """
        return Self._load_vram(
            executor,
            executor.shared[].library.symbols().shapes_load_vram,
            BytesView.of(path).arguments(),
            vram.arguments(),
            values_per_key,
            connectivity,
            gpu_class_ceiling,
            shard_capacity,
            "usearch_shapes_load_vram",
        )

    @staticmethod
    def load_vram_buffer[
        buffer_origin: ImmOrigin, vram_origin: ImmOrigin, //
    ](
        executor: Executor,
        buffer: Span[UInt8, buffer_origin],
        vram: VRAMOptions[vram_origin] = VRAMOptions(),
        values_per_key: Int = 0,
        connectivity: Int = 0,
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a monolith from a memory buffer into a new, mutable index in device memory.
        Calls `usearch_shapes_load_vram_buffer`.

        Parameters:
            buffer_origin: The source bytes' origin, inferred from the argument.
            vram_origin: The placement's viewed device array, inferred from the argument.

        Args:
            executor: The executor the upload runs on; it also supplies its queues.
            buffer: Source holding one serialized monolith.
            vram: The device to place the index on.
            values_per_key: Upper bound on entries sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the bytes cannot be decoded, or a device cannot hold them.
        """
        return Self._load_vram(
            executor,
            executor.shared[].library.symbols().shapes_load_vram_buffer,
            BytesView.of(buffer).arguments(),
            vram.arguments(),
            values_per_key,
            connectivity,
            gpu_class_ceiling,
            shard_capacity,
            "usearch_shapes_load_vram_buffer",
        )

    @staticmethod
    def _load_vram(
        executor: Executor,
        verb: ShapesLoadVRAM,
        source: BytesView[ImmUntrackedOrigin],
        vram: VRAMOptions[ImmUntrackedOrigin],
        values_per_key: Int,
        connectivity: Int,
        gpu_class_ceiling: GPUClass,
        shard_capacity: Int,
        detail: StaticString,
    ) raises Error -> Self:
        """The path and buffer forms share one argument layout, differing only in the verb."""
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ShapesLoadVRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                executor.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.BLOCKING,
                source,
                vram,
                gpu_class_ceiling,
                c_size_t(shard_capacity),
                c_size_t(connectivity),
                c_size_t(values_per_key),
                ProgressArguments(),
            ),
            verb,
        )
        executor.shared[].library._check(written_in(outcome), detail)
        return Self(library=executor.shared[].library, address=written_in(created))

    @staticmethod
    def view_ram[
        path_origin: ImmOrigin, //
    ](
        library: Library, path: StringSpan[path_origin], cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN
    ) raises Error -> Self:
        """Serves a checkpoint in place through a memory mapping, as a read-only index.
        Calls `usearch_shapes_view_ram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.

        Returns:
            The read-only index.

        Raises:
            `Error` if the checkpoint cannot be mapped or decoded.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ShapesViewRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                BytesView.of(path).arguments(),
                cpu_class_ceiling,
            ),
            library.symbols().shapes_view_ram,
        )
        library._check(written_in(outcome), "usearch_shapes_view_ram")
        return Self(library=library, address=written_in(created))

    @staticmethod
    def view_nvme[
        path_origin: ImmOrigin, nvme_origin: ImmOrigin, //
    ](
        executor: Executor,
        path: StringSpan[path_origin],
        nvme: NVMEOptions[nvme_origin] = NVMEOptions(),
        key_table_limit: Int = 0,
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
    ) raises Error -> Self:
        """Serves a checkpoint in place from NVMe drives, read through the executor's rings.
        Calls `usearch_shapes_view_nvme`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            nvme_origin: The options' viewed path array, inferred from the argument.

        Args:
            executor: The NVMe executor whose rings read the checkpoint; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            nvme: The devices the parts are served from; naming none serves each where it points.
            key_table_limit: Bytes of a key table held on the executor's memory domain, which `count`,
                `get` and `sample` read; zero holds none.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.

        Returns:
            The read-only index.

        Raises:
            `Error` with `IO` if the checkpoint cannot be opened.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            ShapesViewNVMEArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                executor.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.BLOCKING,
                BytesView.of(path).arguments(),
                nvme.arguments(),
                cpu_class_ceiling,
                c_size_t(key_table_limit),
            ),
            executor.shared[].library.symbols().shapes_view_nvme,
        )
        executor.shared[].library._check(written_in(outcome), "usearch_shapes_view_nvme")
        return Self(library=executor.shared[].library, address=written_in(created))

    # endregion Lifetime

    # region Receivers

    def on(ref self, ref executor: Executor) -> ShapesIndexOn[ImmOrigin(origin_of(self, executor))]:
        """The same verbs, blocking on `executor`, refused while another call holds it. Binding-only.

        Args:
            executor: The executor every verb runs on; its kind must match the handle's residency.

        Returns:
            A receiver viewing both, which neither may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return ShapesIndexOn[combined](
            Pointer[ShapesIndex, combined](to=self),
            executor.shared,
        )

    def deferred(ref self, ref executor: Executor) -> ShapesIndexDeferredOn[ImmOrigin(origin_of(self, executor))]:
        """The same verbs, each submitted to `executor` and answering a `Deferred` at once. Binding-only.

        Args:
            executor: The executor every verb is submitted to; its kind must match the handle's residency.

        Returns:
            A receiver viewing both, which neither it nor any `Deferred` it answers may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return ShapesIndexDeferredOn[combined](
            Pointer[ShapesIndex, combined](to=self),
            executor.shared,
        )

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` on the calling thread."""
        return _block(self.shared[].library, call^, self.shared[].address, NULL_ADDRESS)

    def cursor(ref self) raises Error -> ShapesCursor[ImmOrigin(origin_of(self))]:
        """Opens a walk over every entry as stored, its pulls on the calling thread.
        Calls `usearch_shapes_cursor_init`.

        Returns:
            The cursor, which uses the index and cannot outlive it.

        Raises:
            `Error` if the index is closed or the cursor finds no memory.
        """
        return ShapesCursor[ImmOrigin(origin_of(self))](self.shared, 0, None)

    def cursor[
        starts_origin: ImmOrigin, //
    ](ref self, starts: Span[Key, starts_origin]) raises Error -> ShapesCursor[ImmOrigin(origin_of(self))]:
        """Opens a walk from `starts`, its pulls on the calling thread. Calls `usearch_shapes_cursor_init`.

        Parameters:
            starts_origin: The start keys' origin, inferred from the argument.

        Args:
            starts: The keys to walk from, the walk yielding their entries first.

        Returns:
            The cursor, which uses the index and cannot outlive it.

        Raises:
            `Error` if the index is closed or the cursor finds no memory.
        """
        return ShapesCursor[ImmOrigin(origin_of(self))](
            self.shared,
            len(starts),
            starts.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
        )

    # endregion Receivers


trait ShapesVerbs:
    """The verbs every blocking receiver offers - the index on the calling thread, and
    `index.on(executor)` on an executor - each written once over the receiver's `_route`."""

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` to its final status on this receiver's executor and answers its result."""
        ...

    def reserve(self, entries: Int, points: Int = 0) raises Error:
        """Reserves room for incoming entries ahead of insertion. Calls `usearch_shapes_reserve`.

        Args:
            entries: The desired total capacity in entries, including the current size.
            points: The expected total points across every entry; zero grows lazily.

        Raises:
            `Error` if the reservation cannot be satisfied.
        """
        _ = self._route(_ShapesReserveCall(entries, points))

    def clear(self) raises Error:
        """Erases every entry, keeping the reserved capacity and the frozen kind. Calls `usearch_shapes_clear`.

        Raises:
            `Error` with `READ_ONLY` if the handle serves its checkpoint in place.
        """
        _ = self._route(_ShapesClearCall())

    def describe(self) raises Error -> ShapesIndexDescription:
        """Reports the frozen metadata and the current counters in one call. Calls `usearch_shapes_describe`.

        Returns:
            The description.

        Raises:
            `Error` if the engine refuses the query.
        """
        return self._route(_ShapesDescribeCall())

    def insert[
        keys_origin: ImmOrigin, shapes_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        keys: Span[Key, keys_origin],
        shapes: TapeView[shapes_origin],
        config: DenseInsertConfig[progress_origin, stats_origin] = DenseInsertConfig(),
    ) raises Error:
        """Adds a tape of shapes under their keys, all or nothing. Calls `usearch_shapes_insert`.

        Parameters:
            keys_origin: The key run's origin, inferred from the argument.
            shapes_origin: The tape's origin, inferred with it.
            progress_origin: The passed progress handler's state, inferred with it.
            stats_origin: The passed telemetry slot's origin, inferred with it.

        Args:
            keys: One key per shape; keys need not be unique, so conformers of one molecule share it.
            shapes: The shapes to insert, a tape of points three scalars wide.
            config: The breadth of the candidates and the telemetry slot.

        Raises:
            `Error` with `SHAPE_MISMATCH` when the keys and shapes differ in count, `OVERFLOW` past
            `values_per_key`, or `READ_ONLY` for a view.
        """
        _ = self._route(_insert_call(keys, shapes, config))

    def refine[
        progress_origin: MutOrigin,
        stats_origin: MutOrigin,
        plan_origin: MutOrigin,
        phase_origin: MutOrigin,
        index_origin: ImmOrigin,
        //,
    ](
        self,
        config: ShapesRefineConfig[
            progress_origin, stats_origin, plan_origin, phase_origin, index_origin
        ] = ShapesRefineConfig(),
    ) raises Error -> DenseRefineReport:
        """Runs one round over the whole graph, healing islands and re-stitching neighborhoods, or
        continues `config.plan`. Calls `usearch_shapes_refine`.

        Parameters:
            progress_origin: The passed progress handler's state, inferred from the argument.
            stats_origin: The passed telemetry slot's origin, inferred from the argument.
            plan_origin: The passed plan's origin, inferred with it.
            phase_origin: The passed phase slot's origin, inferred with it.

        Args:
            config: The round's spending, the handler, the telemetry slot, and the plan and phase slots.

        Returns:
            What the round found and changed, its verdict, and its opening and closing health checks.

        Raises:
            `Error` with `INVALID_ARGUMENT` for a plan on the calling thread, `READ_ONLY` for a view, or
            `CANCELLED` once the handler stops the round.
        """
        return self._route(_refine_call(config))

    def refine_plan_finish(self, plan: ShapesRefinePlan[_]) raises Error -> DenseRefineReport:
        """Closes a refine plan and reopens the index; a refused call leaves the plan live for another try.
        Calls `usearch_shapes_refine_plan_finish`.

        Args:
            plan: The plan a refine on this index and executor opened.

        Returns:
            What the whole plan did to the graph.

        Raises:
            `Error` with `INVALID_ARGUMENT` for a finished plan, and `UNINITIALIZED` for one no refine
            opened.
        """
        return self._route(_ShapesRefinePlanFinishCall(plan.handle.address))

    def health(self) raises Error -> DenseReachability:
        """Measures how much of the graph a search reaches from the root. Calls `usearch_shapes_health`.

        Returns:
            The audit; entries it misses stay unfound until a `refine` re-links them.

        Raises:
            `Error` if the engine refuses the audit.
        """
        return self._route(_ShapesHealthCall())

    def sample[
        shown_origin: ImmOrigin, coordinates_origin: ImmOrigin, focus_origin: ImmOrigin, progress_origin: MutOrigin, //
    ](
        self,
        wanted: Int,
        mut arena: Arena,
        config: DenseSampleConfig[
            shown_origin, coordinates_origin, focus_origin, progress_origin
        ] = DenseSampleConfig(),
    ) raises Error -> DenseDraws[ImmOrigin(origin_of(arena))]:
        """Draws up to `wanted` keys around `config.focus`, or across the whole index, each hanging from
        a shown or earlier draw and placed in three dimensions. Calls `usearch_shapes_sample`.

        Parameters:
            shown_origin: The shown keys' origin, inferred from the config.
            coordinates_origin: Their coordinates' origin, inferred with it.
            focus_origin: The focus keys' origin, inferred with it.
            progress_origin: The passed progress handler's state, inferred with it.

        Args:
            wanted: The upper bound on draws.
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.
            config: The shown keys and their coordinates, the focus and the seed.

        Returns:
            The draws, read in place from the arena.

        Raises:
            `Error` with `SHAPE_MISMATCH` unless there are three coordinates per shown key.
        """
        return self._route(_sample_call[ImmOrigin(origin_of(arena))](wanted, arena._handle, config))

    def search[
        queries_origin: ImmOrigin, predicate_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        queries: TapeView[queries_origin],
        wanted: Int,
        mut arena: Arena,
        config: DenseSearchConfig[predicate_origin, progress_origin, stats_origin] = DenseSearchConfig(),
    ) raises Error -> Matches[ImmOrigin(origin_of(arena))]:
        """Finds the `wanted` nearest entries of every query shape, writing the matches in a passed
        arena. Calls `usearch_shapes_search`.

        Parameters:
            queries_origin: The query tape's origin, inferred from the argument.
            predicate_origin: The passed predicate's state, inferred with it.
            progress_origin: The passed progress handler's state, inferred with it.
            stats_origin: The passed telemetry slot's origin, inferred with it.

        Args:
            queries: The query shapes, a tape of points three scalars wide.
            wanted: Matches per query - the "k"; zero lands only the counts.
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.
            config: The breadth of the candidates, the predicate, and the telemetry slot.

        Returns:
            Every query's matches, nearest first, read in place from the arena.

        Raises:
            `Error` if the engine refuses the search, or a predicate is passed to a VRAM handle.
        """
        return self._route(_search_call[ImmOrigin(origin_of(arena))](queries, wanted, arena._handle, config))

    def count(self, key: Key) raises Error -> ShapesKeyStats:
        """How many entries one key holds, and their point counts. Calls `usearch_shapes_count`.

        Args:
            key: The key whose entries are counted.

        Returns:
            The entries under the key, their total and their largest point count.

        Raises:
            `Error` if the engine refuses the query.
        """
        return self._route(_ShapesCountCall(key))

    def get[
        dtype: DType, kind: ScalarKind = ScalarKind.of[dtype]()
    ](self, key: Key, mut arena: Arena) raises Error -> TapeEntries[dtype, ImmOrigin(origin_of(arena)), 3]:
        """Exports every shape stored under one key into a passed arena, in insertion order and in the
        pose it was inserted in. Calls `usearch_shapes_get`.

        Parameters:
            dtype: The element type the points are read as.
            kind: The scalar kind to export as, converted from storage where it differs, which `dtype`
                must store whole; the kind `dtype` stores by default.

        Args:
            key: The key whose entries are exported.
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.

        Returns:
            The shapes, three scalars per point, read in place from the arena; none when the key is absent.

        Raises:
            `Error` with `UNSUPPORTED` for a kind that is not a whole-byte scalar.
        """
        comptime assert kind.stores[dtype](), "the element type must store the kind whole"
        return self._route(_ShapesGetCall[dtype, kind, ImmOrigin(origin_of(arena))](key, arena._handle))

    def save[path_origin: ImmOrigin, //](self, path: StringSpan[path_origin]) raises Error:
        """Writes a checkpoint, the path extension picking the layout. Calls `usearch_shapes_save`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.

        Args:
            path: Destination path, whose extension picks the layout.

        Raises:
            `Error` if the destination cannot be written, or `UNSUPPORTED` for an NVMe view.
        """
        _ = self._route(_ShapesSaveCall(BytesView.of(path).arguments()))

    def save_buffer(self, mut arena: Arena) raises Error -> Monolith[ImmOrigin(origin_of(arena))]:
        """Serializes the index as one monolith into a passed arena. Calls `usearch_shapes_save_buffer`.

        Args:
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.

        Returns:
            The monolith, read in place from the arena.

        Raises:
            `Error` if the engine refuses the write.
        """
        return self._route(_ShapesSaveBufferCall[ImmOrigin(origin_of(arena))](arena._handle))


struct ShapesIndexOn[origin: ImmOrigin](ImplicitlyCopyable, ShapesVerbs):
    """An index bound to the executor its verbs block on, as `index.on(executor)` answers it. Binding-only.

    Parameters:
        origin: The index and the executor, which this receiver views.
    """

    var index: Pointer[ShapesIndex, Self.origin]
    """The index every verb addresses."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every verb runs on, freed only after the receiver."""

    def __init__(out self, index: Pointer[ShapesIndex, Self.origin], executor: ArcPointer[_Spawned]):
        """Binds an index to an executor.

        Args:
            index: The index every verb addresses.
            executor: The `usearch_executor_t` every verb runs on.
        """
        self.index = index
        self.executor = executor

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` on the bound executor, refused while another call holds it."""
        return _block(self.index[].shared[].library, call^, self.index[].shared[].address, self.executor[].address)


def _refine_call(config: ShapesRefineConfig[...]) -> _ShapesRefineCall:
    """Lowers a refinement's passed slots into its crossing."""
    return _ShapesRefineCall(
        RefineOptionsArguments(c_size_t(config.expansion_factor), c_size_t(config.memory_limit)),
        config.progress.arguments(),
        _slot(config.stats),
        _slot(Optional(Pointer(to=config.plan.value()[].handle))) if config.plan else None,
        _slot(config.phase),
    )


def _insert_call[
    keys_origin: ImmOrigin, shapes_origin: ImmOrigin
](keys: Span[Key, keys_origin], shapes: TapeView[shapes_origin], config: DenseInsertConfig[...]) -> _ShapesInsertCall:
    """Lowers an insertion's viewed inputs into its crossing."""
    return _ShapesInsertCall(
        KeysView.of(keys).arguments(),
        len(keys),
        shapes.view,
        shapes.entries,
        config.expansion_factor,
        config.progress.arguments(),
        _slot(config.stats),
    )


def _sample_call[
    origin: ImmOrigin
](wanted: Int, arena: ArenaHandle, config: DenseSampleConfig[...]) -> _ShapesSampleCall[origin]:
    """Lowers a sample's viewed inputs into its crossing."""
    return _ShapesSampleCall[origin](
        KeysView.of(config.shown).arguments(),
        len(config.shown),
        RowsViewArguments(
            Int(config.shown_coordinates.unsafe_ptr()), c_size_t(3 * size_of[Float32]()), c_size_t(3), ScalarKind.F32
        ),
        len(config.shown_coordinates),
        KeysView.of(config.focus).arguments(),
        len(config.focus),
        wanted,
        config.seed,
        config.progress.arguments(),
        arena,
    )


def _search_call[
    origin: ImmOrigin, queries_origin: ImmOrigin
](
    queries: TapeView[queries_origin],
    wanted: Int,
    arena: ArenaHandle,
    config: DenseSearchConfig[...],
) -> _ShapesSearchCall[origin]:
    """Lowers a search's viewed inputs into its crossing."""
    return _ShapesSearchCall[origin](
        queries.view,
        queries.entries,
        wanted,
        arena,
        config.expansion_factor,
        config.traversal,
        config.predicate.arguments(),
        config.progress.arguments(),
        _slot(config.stats),
    )


struct ShapesIndexDeferredOn[origin: ImmOrigin](ImplicitlyCopyable):
    """An index bound to the executor its verbs are submitted to, as `index.deferred(executor)` answers
    it: every verb answers a `Deferred` at once. Binding-only.

    Parameters:
        origin: The index and the executor, which this receiver views.
    """

    var index: Pointer[ShapesIndex, Self.origin]
    """The index every verb addresses."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every verb is submitted to, freed only after the receiver."""

    def __init__(out self, index: Pointer[ShapesIndex, Self.origin], executor: ArcPointer[_Spawned]):
        """Binds an index to an executor.

        Args:
            index: The index every verb addresses.
            executor: The `usearch_executor_t` every verb is submitted to.
        """
        self.index = index
        self.executor = executor

    def reserve(self, entries: Int, points: Int = 0) -> Deferred[_ShapesReserveCall, Self.origin]:
        """Submits `ShapesVerbs.reserve`. Calls `usearch_shapes_reserve`."""
        return {
            self.index[].shared[].library,
            _ShapesReserveCall(entries, points),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def clear(self) -> Deferred[_ShapesClearCall, Self.origin]:
        """Submits `ShapesVerbs.clear`. Calls `usearch_shapes_clear`."""
        return {
            self.index[].shared[].library,
            _ShapesClearCall(),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def describe(self) -> Deferred[_ShapesDescribeCall, Self.origin]:
        """Submits `ShapesVerbs.describe`. Calls `usearch_shapes_describe`."""
        return {
            self.index[].shared[].library,
            _ShapesDescribeCall(),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def insert[
        keys_origin: ImmOrigin, shapes_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        keys: Span[Key, keys_origin],
        shapes: TapeView[shapes_origin],
        config: DenseInsertConfig[progress_origin, stats_origin] = DenseInsertConfig(),
    ) -> Deferred[
        _ShapesInsertCall,
        ImmOrigin(
            origin_of(
                _anchor[Self.origin](),
                _anchor[keys_origin](),
                _anchor[shapes_origin](),
                _anchor[progress_origin](),
                _anchor[stats_origin](),
            )
        ),
    ]:
        """Submits `ShapesVerbs.insert`; the keys, tape and telemetry slot must stay allocated and unchanged until final.
        Calls `usearch_shapes_insert`."""
        return {
            self.index[].shared[].library,
            _insert_call(keys, shapes, config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def refine[
        progress_origin: MutOrigin,
        stats_origin: MutOrigin,
        plan_origin: MutOrigin,
        phase_origin: MutOrigin,
        index_origin: ImmOrigin,
        //,
    ](
        self,
        config: ShapesRefineConfig[
            progress_origin, stats_origin, plan_origin, phase_origin, index_origin
        ] = ShapesRefineConfig(),
    ) -> Deferred[
        _ShapesRefineCall,
        ImmOrigin(
            origin_of(
                _anchor[Self.origin](),
                _anchor[progress_origin](),
                _anchor[stats_origin](),
                _anchor[plan_origin](),
                _anchor[phase_origin](),
            )
        ),
    ]:
        """Submits `ShapesVerbs.refine`; the telemetry, plan and phase slots must stay allocated and unchanged until final.
        Calls `usearch_shapes_refine`."""
        return {
            self.index[].shared[].library,
            _refine_call(config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def refine_plan_finish(
        self, ref plan: ShapesRefinePlan[_]
    ) -> Deferred[_ShapesRefinePlanFinishCall, ImmOrigin(origin_of(_anchor[Self.origin](), plan))]:
        """Submits `ShapesVerbs.refine_plan_finish`. Calls `usearch_shapes_refine_plan_finish`."""
        return {
            self.index[].shared[].library,
            _ShapesRefinePlanFinishCall(plan.handle.address),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def health(self) -> Deferred[_ShapesHealthCall, Self.origin]:
        """Submits `ShapesVerbs.health`. Calls `usearch_shapes_health`."""
        return {
            self.index[].shared[].library,
            _ShapesHealthCall(),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def sample[
        shown_origin: ImmOrigin, coordinates_origin: ImmOrigin, focus_origin: ImmOrigin, progress_origin: MutOrigin, //
    ](
        self,
        wanted: Int,
        mut arena: Arena,
        config: DenseSampleConfig[
            shown_origin, coordinates_origin, focus_origin, progress_origin
        ] = DenseSampleConfig(),
    ) -> Deferred[
        _ShapesSampleCall[ImmOrigin(origin_of(arena))],
        ImmOrigin(
            origin_of(
                _anchor[Self.origin](),
                _anchor[shown_origin](),
                _anchor[coordinates_origin](),
                _anchor[focus_origin](),
                _anchor[progress_origin](),
            )
        ),
    ]:
        """Submits `ShapesVerbs.sample`; the shown keys, focus and arena must stay allocated and unchanged until final.
        Calls `usearch_shapes_sample`."""
        return {
            self.index[].shared[].library,
            _sample_call[ImmOrigin(origin_of(arena))](wanted, arena._handle, config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def search[
        queries_origin: ImmOrigin, predicate_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        queries: TapeView[queries_origin],
        wanted: Int,
        mut arena: Arena,
        config: DenseSearchConfig[predicate_origin, progress_origin, stats_origin] = DenseSearchConfig(),
    ) -> Deferred[
        _ShapesSearchCall[ImmOrigin(origin_of(arena))],
        ImmOrigin(
            origin_of(
                _anchor[Self.origin](),
                _anchor[queries_origin](),
                _anchor[predicate_origin](),
                _anchor[progress_origin](),
                _anchor[stats_origin](),
            )
        ),
    ]:
        """Submits `ShapesVerbs.search`; the queries, telemetry slot and arena must stay allocated and unchanged until final.
        Calls `usearch_shapes_search`."""
        return {
            self.index[].shared[].library,
            _search_call[ImmOrigin(origin_of(arena))](queries, wanted, arena._handle, config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def count(self, key: Key) -> Deferred[_ShapesCountCall, Self.origin]:
        """Submits `ShapesVerbs.count`. Calls `usearch_shapes_count`."""
        return {
            self.index[].shared[].library,
            _ShapesCountCall(key),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def get[
        dtype: DType, kind: ScalarKind = ScalarKind.of[dtype]()
    ](self, key: Key, mut arena: Arena) -> Deferred[
        _ShapesGetCall[dtype, kind, ImmOrigin(origin_of(arena))], Self.origin
    ]:
        """Submits `ShapesVerbs.get`; the arena must stay allocated and unchanged until final. Calls `usearch_shapes_get`.
        """
        comptime assert kind.stores[dtype](), "the element type must store the kind whole"
        return {
            self.index[].shared[].library,
            _ShapesGetCall[dtype, kind, ImmOrigin(origin_of(arena))](key, arena._handle),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def save[
        path_origin: ImmOrigin, //
    ](self, path: StringSpan[path_origin]) -> Deferred[
        _ShapesSaveCall, ImmOrigin(origin_of(_anchor[Self.origin](), _anchor[path_origin]()))
    ]:
        """Submits `ShapesVerbs.save`; the path must stay allocated and unchanged until final. Calls `usearch_shapes_save`.
        """
        return {
            self.index[].shared[].library,
            _ShapesSaveCall(BytesView.of(path).arguments()),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def save_buffer(
        self, mut arena: Arena
    ) -> Deferred[_ShapesSaveBufferCall[ImmOrigin(origin_of(arena))], Self.origin]:
        """Submits `ShapesVerbs.save_buffer`; the arena must stay allocated and unchanged until final.
        Calls `usearch_shapes_save_buffer`."""
        return {
            self.index[].shared[].library,
            _ShapesSaveBufferCall[ImmOrigin(origin_of(arena))](arena._handle),
            self.index[].shared[].address,
            self.executor[].address,
        }


struct ShapesCursor[origin: ImmOrigin]:
    """A walk over the index contents - `usearch_shapes_cursor_t`.

    Export, migration, and visualization feed off it. It uses the index, so the index cannot be
    released while it lives, and it keeps no executor: its pulls run on the calling thread, or
    block on the executor `on` names for each of them.

    Parameters:
        origin: The index, which the cursor views.
    """

    var index: ArcPointer[_Opened]
    """The `usearch_shapes_index_t` the cursor was opened on, which every pull names again, freed only after it."""
    var address: Address
    """The `usearch_shapes_cursor_t` this struct owns."""

    def __init__(
        out self,
        index: ArcPointer[_Opened],
        starts_count: Int,
        starts: Optional[Pointer[Key, ImmUntrackedOrigin]],
    ) raises Error:
        """Opens a cursor over `index`. Calls `usearch_shapes_cursor_init`.

        Args:
            index: The handle to scan.
            starts_count: The start keys at `starts`; zero walks every entry as stored.
            starts: The first start key, or `None` for none.

        Raises:
            `Error` if the index is closed or the cursor finds no memory.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            DenseCursorInitArguments(
                index[].address,
                NULL_ADDRESS,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                c_size_t(starts_count),
                starts,
                created.unsafe_origin_cast[MutUntrackedOrigin](),
            ),
            index[].library.symbols().shapes_cursor_init,
        )
        index[].library._check(written_in(outcome), "usearch_shapes_cursor_init")
        self.index = index
        self.address = written_in(created)

    def __deinit__(deinit self):
        """Releases the cursor, then lets go of the index. Calls `usearch_shapes_cursor_free`."""
        self.index[].library.symbols().shapes_cursor_free(self.address)
        _ = self.index^

    def next_keys(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena, skipping their links.
        Calls `usearch_shapes_cursor_next`.

        Args:
            wanted: The upper bound on keys this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self._next(
            _ShapesCursorNextCall[ImmOrigin(origin_of(arena))](self.address, False, wanted, arena._handle),
            NULL_ADDRESS,
        )

    def next_links(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena, each with the keys it links to.
        Calls `usearch_shapes_cursor_next`.

        Args:
            wanted: The upper bound on entries this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys and their links, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self._next(
            _ShapesCursorNextCall[ImmOrigin(origin_of(arena))](self.address, True, wanted, arena._handle),
            NULL_ADDRESS,
        )

    def on(ref self, ref executor: Executor) -> ShapesCursorOn[Self.origin, ImmOrigin(origin_of(self, executor))]:
        """The receiver whose pulls block on `executor`, named again for every pull. Binding-only.

        Args:
            executor: The executor every pull runs on; its kind must match the index's residency.

        Returns:
            A receiver viewing the cursor and the executor, which neither may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return ShapesCursorOn[Self.origin, combined](
            Pointer[ShapesCursor[Self.origin], combined](to=self),
            executor.shared,
        )

    def _next[C: Call](self, var call: C, executor: Address) raises Error -> C.Result:
        """One blocking pull on `executor`, or on the calling thread for `NULL_ADDRESS`."""
        return _block(self.index[].library, call^, self.index[].address, executor)


struct ShapesCursorOn[cursor_origin: ImmOrigin, origin: ImmOrigin]:
    """A cursor's pulls blocking on one executor, as `ShapesCursor.on` makes them. Binding-only.

    Parameters:
        cursor_origin: The index the cursor views.
        origin: The cursor and the executor, which this receiver views.
    """

    var cursor: Pointer[ShapesCursor[Self.cursor_origin], Self.origin]
    """The cursor every pull advances."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every pull runs on, freed only after the receiver."""

    def __init__(
        out self, cursor: Pointer[ShapesCursor[Self.cursor_origin], Self.origin], executor: ArcPointer[_Spawned]
    ):
        """Binds a cursor to an executor.

        Args:
            cursor: The cursor every pull advances.
            executor: The `usearch_executor_t` every pull runs on.
        """
        self.cursor = cursor
        self.executor = executor

    def next_keys(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena on the bound executor, skipping their
        links. Calls `usearch_shapes_cursor_next`.

        Args:
            wanted: The upper bound on keys this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self.cursor[]._next(
            _ShapesCursorNextCall[ImmOrigin(origin_of(arena))](self.cursor[].address, False, wanted, arena._handle),
            self.executor[].address,
        )

    def next_links(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena on the bound executor, each with the
        keys it links to. Calls `usearch_shapes_cursor_next`.

        Args:
            wanted: The upper bound on entries this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys and their links, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self.cursor[]._next(
            _ShapesCursorNextCall[ImmOrigin(origin_of(arena))](self.cursor[].address, True, wanted, arena._handle),
            self.executor[].address,
        )


# endregion Index

# region Reshard


def shapes_reshard[
    sources_origin: ImmOrigin,
    targets_origin: ImmOrigin,
    progress_origin: MutOrigin,
    stats_origin: MutOrigin,
    plan_origin: MutOrigin,
    phase_origin: MutOrigin,
    indexes_origin: ImmOrigin,
    //,
](
    executor: Executor,
    sources: Span[ShapesIndex, sources_origin],
    targets: Span[ShapesIndex, targets_origin],
    config: ShapesReshardConfig[
        progress_origin, stats_origin, plan_origin, phase_origin, indexes_origin
    ] = ShapesReshardConfig(),
) raises Error -> DenseRefineReport:
    """Moves the entries of `sources` into `targets`, keeping their links, then runs a round on every
    target that took entries. Calls `usearch_shapes_reshard`.

    Several sources into one target among them gather into it, and one source into several empty
    targets cuts it into one graph-local part apiece; a source the targets do not name ends empty and
    live.

    Parameters:
        sources_origin: The sources' origin, inferred from the argument.
        targets_origin: The targets' origin, inferred from the argument.
        progress_origin: The passed progress handler's state, inferred from the config.
        stats_origin: The passed telemetry slot's origin, inferred from the config.
        plan_origin: The passed plan's origin, inferred with it.
        phase_origin: The passed phase slot's origin, inferred with it.

    Args:
        executor: The executor every move and the closing rounds fan out over; it also supplies its queues.
        sources: The indexes whose entries move, each named once.
        targets: The indexes the entries move into, each named once, a source itself or empty.
        config: The rounds' spending, the seed of a cut, the handler, and the telemetry, plan and
            phase slots.

    Returns:
        What the closing rounds did to the graphs.

    Raises:
        `Error` with `INVALID_ARGUMENT` for an empty list or an index named twice, `CONFIG_MISMATCH`
        for a target neither a source nor empty, or `UNSUPPORTED` for one index recut in place or
        several sources into several targets.
    """
    return _block(
        executor.shared[].library, _ShapesReshardCall(sources, targets, config), NULL_ADDRESS, executor.shared[].address
    )


def shapes_reshard_deferred[
    sources_origin: ImmOrigin,
    targets_origin: ImmOrigin,
    progress_origin: MutOrigin,
    stats_origin: MutOrigin,
    plan_origin: MutOrigin,
    phase_origin: MutOrigin,
    indexes_origin: ImmOrigin,
    //,
](
    ref executor: Executor,
    sources: Span[ShapesIndex, sources_origin],
    targets: Span[ShapesIndex, targets_origin],
    config: ShapesReshardConfig[
        progress_origin, stats_origin, plan_origin, phase_origin, indexes_origin
    ] = ShapesReshardConfig(),
) -> Deferred[
    _ShapesReshardCall,
    ImmOrigin(
        origin_of(
            executor,
            _anchor[sources_origin](),
            _anchor[targets_origin](),
            _anchor[progress_origin](),
            _anchor[stats_origin](),
            _anchor[plan_origin](),
            _anchor[phase_origin](),
            _anchor[indexes_origin](),
        )
    ),
]:
    """Submits `shapes_reshard` to `executor`, answering a `Deferred` at once; the indexes and slots
    must stay allocated and unchanged until final. Calls `usearch_shapes_reshard`."""
    return {
        executor.shared[].library,
        _ShapesReshardCall(sources, targets, config),
        NULL_ADDRESS,
        executor.shared[].address,
    }


def shapes_reshard_plan_finish(executor: Executor, plan: ShapesReshardPlan[_]) raises Error -> DenseRefineReport:
    """Closes a reshard plan and reopens every index it names; a refused call leaves the plan live for
    another try.
    Calls `usearch_shapes_reshard_plan_finish`.

    Args:
        executor: The executor the plan was opened with; it also supplies its queues.
        plan: The plan a reshard opened.

    Returns:
        What the whole plan did to the graphs; zeros while entries were still to move.

    Raises:
        `Error` with `INVALID_ARGUMENT` for a finished plan, or one opened with another executor, and
        `UNINITIALIZED` for one no reshard opened.
    """
    return _block(
        executor.shared[].library,
        _ShapesReshardPlanFinishCall(plan.handle.address),
        NULL_ADDRESS,
        executor.shared[].address,
    )


def shapes_reshard_plan_finish_deferred(
    ref executor: Executor, ref plan: ShapesReshardPlan[_]
) -> Deferred[_ShapesReshardPlanFinishCall, ImmOrigin(origin_of(executor, plan))]:
    """Submits `shapes_reshard_plan_finish` to `executor`, answering a `Deferred` at once.
    Calls `usearch_shapes_reshard_plan_finish`."""
    return {
        executor.shared[].library,
        _ShapesReshardPlanFinishCall(plan.handle.address),
        NULL_ADDRESS,
        executor.shared[].address,
    }


# endregion Reshard

# region Metadata


def _read_metadata(
    executor: Executor, verb: ShapesMetadataRead, source: BytesView[ImmUntrackedOrigin], detail: StaticString
) raises Error -> ShapesMetadata:
    """The path and buffer forms share one argument layout, differing only in the verb."""
    var described = stack_allocation[1, ShapesMetadata]()
    described[unsafe_offset=0] = ShapesMetadata()
    var outcome = stack_allocation[1, Outcome]()
    outcome[unsafe_offset=0] = Outcome()
    _cross(
        ShapesMetadataReadArguments(
            executor.shared[].address,
            outcome.unsafe_origin_cast[MutUntrackedOrigin](),
            Completion.BLOCKING,
            source,
            described.unsafe_origin_cast[MutUntrackedOrigin](),
        ),
        verb,
    )
    executor.shared[].library._check(written_in(outcome), detail)
    return written_in(described)


def shapes_metadata_read[
    path_origin: ImmOrigin, //
](executor: Executor, path: StringSpan[path_origin]) raises Error -> ShapesMetadata:
    """Reads a checkpoint's kind, storage and point count without loading it.
    Calls `usearch_shapes_metadata_read`.

    Parameters:
        path_origin: The path bytes' origin, inferred from the argument.

    Args:
        executor: The executor the read runs on; it also supplies its queues.
        path: The manifest of a sharded checkpoint, or a single monolith.

    Returns:
        The kind, storage, point count and connectivity the checkpoint froze.

    Raises:
        `Error` if the checkpoint cannot be opened or its header cannot be decoded.
    """
    return _read_metadata(
        executor,
        executor.shared[].library.symbols().shapes_metadata_read,
        BytesView.of(path).arguments(),
        "usearch_shapes_metadata_read",
    )


def shapes_metadata_read_buffer[
    buffer_origin: ImmOrigin, //
](executor: Executor, buffer: Span[UInt8, buffer_origin]) raises Error -> ShapesMetadata:
    """Reads a serialized monolith's kind, storage and point count without loading it.
    Calls `usearch_shapes_metadata_read_buffer`.

    Parameters:
        buffer_origin: The source bytes' origin, inferred from the argument.

    Args:
        executor: The executor the read runs on; it also supplies its queues.
        buffer: Source holding one serialized monolith.

    Returns:
        The kind, storage, point count and connectivity the monolith froze.

    Raises:
        `Error` if the bytes cannot be decoded.
    """
    return _read_metadata(
        executor,
        executor.shared[].library.symbols().shapes_metadata_read_buffer,
        BytesView.of(buffer).arguments(),
        "usearch_shapes_metadata_read_buffer",
    )


# endregion Metadata
