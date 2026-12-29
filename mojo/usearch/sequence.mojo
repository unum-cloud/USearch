"""Similarity search over variable-length sequences: the index, its receivers, and its cursor.

Proteins, DNA, RNA and UTF-8 text arrive as a `TapeView` of bytes, every sequence end to end between
Apache Arrow offsets, and score under a protein alignment, a DNA overlap or a UTF-8 containment, each
under its own costs or the `SequenceCosts` an index is given.

The verbs mirror the dense ones, and so do the receivers: verbs on the index run on the calling
thread, `index.on(executor)` blocks on that executor, and `index.deferred(executor)` submits there
and answers a `Deferred` at once. The reports, the telemetry, the phases and the insert and search
knobs are the dense module's own, since the C interface shares them across every modality.

File: mojo/usearch/sequence.mojo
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
    Status,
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
struct SequenceMetric(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """The sequence metrics - `usearch_sequence_metric_t`: what the sequences are, the form they are stored
    in, and the score ranking them. Every metric stores a sequence folded, and a get returns the stored
    form, never the bytes an insertion passed. `Library.sequence_metric_name` spells each one as the engine
    does."""

    var code: c_int
    """The raw `usearch_sequence_metric_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """No metric named - an unset field, refused by every constructor."""
    comptime PROTEIN_ALIGNMENT = Self(1)
    """Global alignment of proteins with linear gaps: BLOSUM62 with a gap of 7 over the 20 amino acids, B, Z,
    X and the stop in either case, any other byte as X, unless the index names its own costs. A stored
    sequence reads back as its class codes, five bits apiece, little-endian behind one byte counting the
    slots the last bytes leave unused."""
    comptime DNA_OVERLAP = Self(2)
    """Shifted overlap of DNA or RNA: the cost of aligning two sequences where one slides over the other, at
    the shift most windows of 12 and 19 symbols vote for, on either strand. Bytes fold into the classes of
    A, C, G and T in either case, U read as T and any other byte as T. A stored sequence reads back as its
    class codes, one byte apiece."""
    comptime UTF8_CONTAINMENT = Self(3)
    """Window containment of UTF-8 text: the share of the query's distinct windows of 5 and 8 bytes the
    stored side lacks, whatever the case. Text is case-folded before it is stored or scored, which may
    lengthen it up to three times, and a stored text reads back folded. Takes no costs."""


@fieldwise_init
struct SequenceCostsArguments(ImplicitlyCopyable):
    """`usearch_sequence_costs_t`."""

    var similarities: Address
    var gap: Int8


struct SequenceCosts[similarities_origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """How alike two bytes are and the cost of leaving one unaligned - `usearch_sequence_costs_t` - where an
    index scores by other costs than its metric's own.

    Similarities fold bytes sharing their rows and columns into at most 32 classes; a DNA overlap needs
    costs folding bytes into exactly four classes holding A, C, G and T apart. A checkpoint records the
    costs, so loads and views take none.

    Parameters:
        similarities_origin: The viewed similarities, named so they outlive every call they cross.
    """

    var similarities: Span[Int8, Self.similarities_origin]
    """Row-major 256x256 signed similarities between raw bytes."""
    var gap: Int8
    """Cost of one unaligned symbol."""

    def __init__(out self, similarities: Span[Int8, Self.similarities_origin], gap: Int8):
        """Describes costs.

        Args:
            similarities: Row-major 256x256 signed similarities between raw bytes.
            gap: Cost of one unaligned symbol.
        """
        self.similarities = similarities
        self.gap = gap

    def arguments(self) raises Error -> SequenceCostsArguments:
        """The costs as the engine reads them, their view erased.

        Returns:
            The first similarity and the gap cost.

        Raises:
            `Error` with `SHAPE_MISMATCH` for similarities other than 256x256.
        """
        # The table crosses as a pointer with no count, so only this side can see one short.
        if len(self.similarities) != 256 * 256:
            raise Error(Status.SHAPE_MISMATCH, "SequenceCosts.similarities")
        return SequenceCostsArguments(Int(self.similarities.unsafe_ptr()), self.gap)


@fieldwise_init
struct SequenceOptions[similarities_origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """The metric an empty index freezes - what `usearch_sequence_init_ram_t` and
    `usearch_sequence_init_vram_t` share, without the placement each names its own way.

    Parameters:
        similarities_origin: The costs' viewed similarities, inferred where costs name them.
    """

    var metric: SequenceMetric
    """What the sequences are and the score ranking them."""
    var costs: Optional[SequenceCosts[Self.similarities_origin]]
    """The optional costs; absent for the metric's own, and refused for `UTF8_CONTAINMENT`."""
    var connectivity: c_size_t
    """The connections-per-node bound; zero derives."""
    var sketch_bytes: c_size_t
    """Bytes of the sketch in front of each stored sequence, a multiple of four; zero takes the metric's default,
    and `DNA_OVERLAP` keeps none and refuses any."""
    var values_per_key: c_size_t
    """Upper bound on entries sharing one key; zero is unbounded."""

    def __init__(
        out self,
        metric: SequenceMetric = SequenceMetric.UTF8_CONTAINMENT,
        costs: Optional[SequenceCosts[Self.similarities_origin]] = Optional[SequenceCosts[Self.similarities_origin]](),
        connectivity: Int = 0,
        sketch_bytes: Int = 0,
        values_per_key: Int = 0,
    ):
        """Describes an index by its metric, UTF-8 containment unless told otherwise.

        Args:
            metric: The metric the graph is frozen under.
            costs: The optional costs; absent for the metric's own.
            connectivity: The connections-per-node bound; zero derives.
            sketch_bytes: Bytes of the sketch in front of each stored sequence; zero takes the metric's default.
            values_per_key: Upper bound on entries sharing one key; zero is unbounded.
        """
        self.metric = metric
        self.costs = costs
        self.connectivity = c_size_t(connectivity)
        self.sketch_bytes = c_size_t(sketch_bytes)
        self.values_per_key = c_size_t(values_per_key)


def _pass_costs[
    similarities_origin: ImmOrigin
](
    costs: Optional[SequenceCosts[similarities_origin]], slot: Pointer[SequenceCostsArguments, MutAnyOrigin]
) raises Error -> Optional[Pointer[SequenceCostsArguments, ImmUntrackedOrigin]]:
    """Writes optional costs into `slot`, which outlives the call, and answers the pointer the engine reads."""
    guard case .some(named) = costs else:
        return None
    slot[] = named.arguments()
    var viewed = Pointer[SequenceCostsArguments, ImmOrigin(origin_of(slot[]))](to=slot[])
    return viewed.unsafe_origin_cast[ImmUntrackedOrigin]()


@fieldwise_init
struct SequenceMetadata(Defaultable, ImplicitlyCopyable):
    """The kind a checkpoint froze - `usearch_sequence_metadata_t`, a pure output."""

    var metric: SequenceMetric
    """The scoring kind the checkpoint scores with."""
    var connectivity: c_size_t
    """Connections per node the graph was built with."""
    var classes: c_size_t
    """Classes the recorded costs folded bytes into; zero for a containment."""
    var sketch_bytes: c_size_t
    """Bytes of the sketch in front of each stored sequence; zero when the metric keeps none."""

    def __init__(out self):
        """Names no kind, so an unwritten slot reads as an unanswered probe."""
        self.metric = SequenceMetric.UNKNOWN
        self.connectivity = c_size_t(0)
        self.classes = c_size_t(0)
        self.sketch_bytes = c_size_t(0)


@fieldwise_init
struct SequenceIndexDescription(Defaultable, ImplicitlyCopyable):
    """`usearch_sequence_index_description_t`: a live index's frozen metadata and current counters."""

    var metadata: SequenceMetadata
    """The frozen kind and connectivity, as a checkpoint reports them."""
    var size: c_size_t
    """Stored entries."""
    var capacity: c_size_t
    """Entries hosted without growing again."""
    var memory_usage: c_size_t
    """Bytes the handle holds; traversal scratch is the executor's."""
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
        self.metadata = SequenceMetadata()
        self.size = c_size_t(0)
        self.capacity = c_size_t(0)
        self.memory_usage = c_size_t(0)
        self.cpu_class = CPUClass.UNKNOWN
        self.gpu_class = GPUClass.UNKNOWN
        self.shards_count = c_size_t(0)
        self.load_path = LoadPath.NONE


@fieldwise_init
struct SequenceKeyStats(Defaultable, ImplicitlyCopyable):
    """What `count` reports for one key - `usearch_sequence_key_stats_t`."""

    var entries: c_size_t
    """Entries stored under the key; zero means the index holds none."""
    var total_bytes: c_size_t
    """Bytes those entries hold together, which sizes a `get`."""
    var largest_bytes: c_size_t
    """Bytes of the longest of them."""

    def __init__(out self):
        """Zeroes every count, which is what a failed call leaves."""
        self.entries = c_size_t(0)
        self.total_bytes = c_size_t(0)
        self.largest_bytes = c_size_t(0)


struct SequenceRefinePlan[origin: ImmOrigin](Movable):
    """One refine in flight - `usearch_sequence_refine_plan_t`. Binding-only.

    Passed through `SequenceRefineConfig.plan`, it opens on the first refine, stays live past a cancel or the
    end of a round, continues on every later refine, and closes with `refine_plan_finish`. That finish,
    or its release by `usearch_sequence_refine_plan_free`, reopens the index, which admits no insertion and
    no save until then.
    """

    var handle: PlanHandle
    """The opaque handle, and the index and executor every refine naming the plan names."""

    def __init__(
        out self: SequenceRefinePlan[ImmOrigin(origin_of(index))], ref index: SequenceIndex, executor: Executor
    ):
        """A plan no refine opened yet, which keeps `index` and `executor` alive as long as it is.

        Args:
            index: The index every refine naming the plan runs on.
            executor: The executor every refine naming the plan runs on.
        """
        self.handle = PlanHandle(
            executor,
            executor.shared[].library.symbols().sequence_refine_plan_free,
            [index.shared[].address, executor.shared[].address],
            [index.shared],
        )


struct SequenceReshardPlan[origin: ImmOrigin](Movable):
    """One reshard in flight - `usearch_sequence_reshard_plan_t`, with its own lists of sources and targets.
    Binding-only.

    Passed through `SequenceReshardConfig.plan`, it opens on the first reshard, stays live past a cancel,
    moves what is still pending and continues the rounds on every later one, and closes with
    `sequence_reshard_plan_finish`. That finish, or its release by `usearch_sequence_reshard_plan_free`,
    reopens every index it names, which admit no insertion and no save until then.
    """

    var handle: PlanHandle
    """The opaque handle, and the indexes and executor every reshard naming the plan names."""

    def __init__[
        sources_origin: ImmOrigin, targets_origin: ImmOrigin, //
    ](
        out self: SequenceReshardPlan[ImmOrigin(origin_of(_anchor[sources_origin](), _anchor[targets_origin]()))],
        sources: Span[SequenceIndex, sources_origin],
        targets: Span[SequenceIndex, targets_origin],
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
            executor.shared[].library.symbols().sequence_reshard_plan_free,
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


struct SequenceRefineConfig[
    progress_origin: MutOrigin = MutUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
    plan_origin: MutOrigin = MutUntrackedOrigin,
    phase_origin: MutOrigin = MutUntrackedOrigin,
    index_origin: ImmOrigin = ImmUntrackedOrigin,
](ImplicitlyCopyable):
    """The knobs of `usearch_sequence_refine_t`; zeroed or absent ones derive what the C interface derives.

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
    var plan: Optional[Pointer[SequenceRefinePlan[Self.index_origin], Self.plan_origin]]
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
        plan: Optional[Pointer[SequenceRefinePlan[Self.index_origin], Self.plan_origin]] = Optional[
            Pointer[SequenceRefinePlan[Self.index_origin], Self.plan_origin]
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


struct SequenceReshardConfig[
    progress_origin: MutOrigin = MutUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
    plan_origin: MutOrigin = MutUntrackedOrigin,
    phase_origin: MutOrigin = MutUntrackedOrigin,
    indexes_origin: ImmOrigin = ImmUntrackedOrigin,
](ImplicitlyCopyable):
    """The knobs of `usearch_sequence_reshard_t`; zeroed or absent ones derive what the C interface derives.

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
    var plan: Optional[Pointer[SequenceReshardPlan[Self.indexes_origin], Self.plan_origin]]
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
        plan: Optional[Pointer[SequenceReshardPlan[Self.indexes_origin], Self.plan_origin]] = Optional[
            Pointer[SequenceReshardPlan[Self.indexes_origin], Self.plan_origin]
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
struct SequenceInitRAMArguments(ImplicitlyCopyable):
    """`usearch_sequence_init_ram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var metric: SequenceMetric
    var costs: Optional[Pointer[SequenceCostsArguments, ImmUntrackedOrigin]]
    var connectivity: c_size_t
    var sketch_bytes: c_size_t
    var values_per_key: c_size_t
    var ram: RAMOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var shard_capacity: c_size_t
    var memory_limit: c_size_t


@fieldwise_init
struct SequenceInitVRAMArguments(ImplicitlyCopyable):
    """`usearch_sequence_init_vram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var metric: SequenceMetric
    var costs: Optional[Pointer[SequenceCostsArguments, ImmUntrackedOrigin]]
    var connectivity: c_size_t
    var sketch_bytes: c_size_t
    var values_per_key: c_size_t
    var vram: VRAMOptions[ImmUntrackedOrigin]
    var gpu_class_ceiling: GPUClass
    var shard_capacity: c_size_t


@fieldwise_init
struct SequenceLoadRAMArguments(ImplicitlyCopyable):
    """`usearch_sequence_load_ram_t`, and `usearch_sequence_load_ram_buffer_t` with `source` a buffer."""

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
    var sketch_bytes: c_size_t
    var values_per_key: c_size_t
    var progress: ProgressArguments[MutUntrackedOrigin]


@fieldwise_init
struct SequenceLoadVRAMArguments(ImplicitlyCopyable):
    """`usearch_sequence_load_vram_t`, and `usearch_sequence_load_vram_buffer_t` with `source` a buffer."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var source: BytesView[ImmUntrackedOrigin]
    var vram: VRAMOptions[ImmUntrackedOrigin]
    var gpu_class_ceiling: GPUClass
    var shard_capacity: c_size_t
    var connectivity: c_size_t
    var sketch_bytes: c_size_t
    var values_per_key: c_size_t
    var progress: ProgressArguments[MutUntrackedOrigin]


@fieldwise_init
struct SequenceViewRAMArguments(ImplicitlyCopyable):
    """`usearch_sequence_view_ram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var path: BytesView[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass


@fieldwise_init
struct SequenceViewNVMEArguments(ImplicitlyCopyable):
    """`usearch_sequence_view_nvme_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var path: BytesView[ImmUntrackedOrigin]
    var nvme: NVMEOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var sketch_bytes: c_size_t
    var key_table_limit: c_size_t


@fieldwise_init
struct SequenceReserveArguments(ImplicitlyCopyable):
    """`usearch_sequence_reserve_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var entries: c_size_t
    var payload_bytes: c_size_t


@fieldwise_init
struct SequenceDescribeArguments(ImplicitlyCopyable):
    """`usearch_sequence_describe_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var description: Pointer[SequenceIndexDescription, MutUntrackedOrigin]


@fieldwise_init
struct SequenceInsertArguments(ImplicitlyCopyable):
    """`usearch_sequence_insert_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var count: c_size_t
    var keys: KeysView[ImmUntrackedOrigin]
    var sequences: TapeViewArguments
    var expansion_factor: c_size_t
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]


@fieldwise_init
struct SequenceRefineArguments(ImplicitlyCopyable):
    """`usearch_sequence_refine_t`."""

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
struct SequenceSearchArguments(ImplicitlyCopyable):
    """`usearch_sequence_search_t`."""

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
struct SequenceCountArguments(ImplicitlyCopyable):
    """`usearch_sequence_count_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var key: KeyBytes
    var key_stats: Pointer[SequenceKeyStats, MutUntrackedOrigin]


@fieldwise_init
struct SequenceGetArguments(ImplicitlyCopyable):
    """`usearch_sequence_get_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var key: KeyBytes
    var sequences: Pointer[TapeViewArguments, MutUntrackedOrigin]
    var written: Pointer[c_size_t, MutUntrackedOrigin]
    var arena: Address


@fieldwise_init
struct SequenceReshardArguments(ImplicitlyCopyable):
    """`usearch_sequence_reshard_t`."""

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
struct SequenceMetadataReadArguments(ImplicitlyCopyable):
    """`usearch_sequence_metadata_read_t`, and `usearch_sequence_metadata_read_buffer_t` with `source` a
    buffer."""

    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var source: BytesView[ImmUntrackedOrigin]
    var metadata: Pointer[SequenceMetadata, MutUntrackedOrigin]


comptime SequenceInitRAM = Verb[SequenceInitRAMArguments]
comptime SequenceInitVRAM = Verb[SequenceInitVRAMArguments]
comptime SequenceLoadRAM = Verb[SequenceLoadRAMArguments]
comptime SequenceLoadVRAM = Verb[SequenceLoadVRAMArguments]
comptime SequenceViewRAM = Verb[SequenceViewRAMArguments]
comptime SequenceViewNVME = Verb[SequenceViewNVMEArguments]
comptime SequenceReserve = Verb[SequenceReserveArguments]
comptime SequenceClear = Verb[DenseClearArguments]
comptime SequenceDescribe = Verb[SequenceDescribeArguments]
comptime SequenceInsert = Verb[SequenceInsertArguments]
comptime SequenceRefine = Verb[SequenceRefineArguments]
comptime SequenceRefinePlanFinish = Verb[DenseRefinePlanFinishArguments]
comptime SequenceHealth = Verb[DenseHealthArguments]
comptime SequenceReshard = Verb[SequenceReshardArguments]
comptime SequenceReshardPlanFinish = Verb[DenseReshardPlanFinishArguments]
comptime SequenceSample = Verb[DenseSampleArguments]
comptime SequenceSearch = Verb[SequenceSearchArguments]
comptime SequenceCount = Verb[SequenceCountArguments]
comptime SequenceGet = Verb[SequenceGetArguments]
comptime SequenceCursorInit = Verb[DenseCursorInitArguments]
comptime SequenceCursorNext = Verb[DenseCursorNextArguments]
comptime SequenceSave = Verb[DenseSaveArguments]
comptime SequenceSaveBuffer = Verb[DenseSaveBufferArguments]
comptime SequenceMetadataRead = Verb[SequenceMetadataReadArguments]


# endregion Arguments

# region Calls


@fieldwise_init
struct _SequenceReserveCall(Call):
    """The crossing of `usearch_sequence_reserve`."""

    comptime Arguments = SequenceReserveArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_sequence_reserve"
    var entries: Int
    var payload_bytes: Int

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_reserve

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.entries),
            c_size_t(self.payload_bytes),
        }

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _SequenceClearCall(Call):
    """The crossing of `usearch_sequence_clear`."""

    comptime Arguments = DenseClearArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_sequence_clear"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_clear

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion}

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _SequenceDescribeCall(Call):
    """The crossing of `usearch_sequence_describe`."""

    comptime Arguments = SequenceDescribeArguments
    comptime Outputs = SequenceIndexDescription
    comptime Result = SequenceIndexDescription
    comptime symbol: StaticString = "usearch_sequence_describe"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_describe

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, outputs}

    def conclude(deinit self, outputs: SequenceIndexDescription, viewing: ArenaRead) -> SequenceIndexDescription:
        return outputs


@fieldwise_init
struct _SequenceCountCall(Call):
    """The crossing of `usearch_sequence_count`."""

    comptime Arguments = SequenceCountArguments
    comptime Outputs = SequenceKeyStats
    comptime Result = SequenceKeyStats
    comptime symbol: StaticString = "usearch_sequence_count"
    var key: Key

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_count

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, KeyBytes.of(self.key), outputs}

    def conclude(deinit self, outputs: SequenceKeyStats, viewing: ArenaRead) -> SequenceKeyStats:
        return outputs


@fieldwise_init
struct SequenceGetOutputs(Defaultable, ImplicitlyCopyable):
    """What `usearch_sequence_get` writes through its pointers."""

    var sequences: TapeViewArguments
    var written: c_size_t

    def __init__(out self):
        """Nothing exported."""
        self.sequences = _no_tape()
        self.written = c_size_t(0)


@fieldwise_init
struct _SequenceGetCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_sequence_get`, which uses the arena its tape lands in."""

    comptime Arguments = SequenceGetArguments
    comptime Outputs = SequenceGetOutputs
    comptime Result = TapeEntries[DType.uint8, Self.origin]
    comptime symbol: StaticString = "usearch_sequence_get"
    var key: Key
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_get

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            KeyBytes.of(self.key),
            Pointer(to=outputs[].sequences),
            Pointer(to=outputs[].written),
            self.arena.address,
        }

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: SequenceGetOutputs, viewing: ArenaRead) -> Self.Result:
        return {outputs.sequences, Int(outputs.written), viewing}


@fieldwise_init
struct _SequenceInsertCall(Call):
    """The crossing of `usearch_sequence_insert`."""

    comptime Arguments = SequenceInsertArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_sequence_insert"
    var keys: KeysView[ImmUntrackedOrigin]
    var keys_count: Int
    var sequences: TapeViewArguments
    var count: Int
    var expansion_factor: Int
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_insert

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.count),
            self.keys,
            self.sequences,
            c_size_t(self.expansion_factor),
            self.progress,
            self.stats,
        }

    def lengths_agree(self) -> Bool:
        return self.keys_count == self.count

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _SequenceRefineCall(Call):
    """The crossing of `usearch_sequence_refine`."""

    comptime Arguments = SequenceRefineArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_sequence_refine"
    var refine: RefineOptionsArguments
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]
    var plan: Optional[Pointer[PlanHandle, MutUntrackedOrigin]]
    var phase: Optional[Pointer[PhaseProgress, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_refine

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
struct _SequenceRefinePlanFinishCall(Call):
    """The crossing of `usearch_sequence_refine_plan_finish`."""

    comptime Arguments = DenseRefinePlanFinishArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_sequence_refine_plan_finish"
    var plan: Address

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_refine_plan_finish

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, self.plan, outputs}

    def conclude(deinit self, outputs: DenseRefineReport, viewing: ArenaRead) -> DenseRefineReport:
        return outputs


@fieldwise_init
struct _SequenceHealthCall(Call):
    """The crossing of `usearch_sequence_health`."""

    comptime Arguments = DenseHealthArguments
    comptime Outputs = DenseReachability
    comptime Result = DenseReachability
    comptime symbol: StaticString = "usearch_sequence_health"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_health

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, outputs}

    def conclude(deinit self, outputs: DenseReachability, viewing: ArenaRead) -> DenseReachability:
        return outputs


struct _SequenceReshardCall(Call):
    """The crossing of `usearch_sequence_reshard`, which keeps the handle lists on the heap until the
    call is final."""

    comptime Arguments = SequenceReshardArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_sequence_reshard"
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
        sources: Span[SequenceIndex, sources_origin],
        targets: Span[SequenceIndex, targets_origin],
        config: SequenceReshardConfig[...],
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
        return library.symbols().sequence_reshard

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
struct _SequenceReshardPlanFinishCall(Call):
    """The crossing of `usearch_sequence_reshard_plan_finish`."""

    comptime Arguments = DenseReshardPlanFinishArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_sequence_reshard_plan_finish"
    var plan: Address

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_reshard_plan_finish

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.executor, head.outcome, head.completion, self.plan, outputs}

    def conclude(deinit self, outputs: DenseRefineReport, viewing: ArenaRead) -> DenseRefineReport:
        return outputs


@fieldwise_init
struct _SequenceSampleCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_sequence_sample`, which uses the arena its draws are written in."""

    comptime Arguments = DenseSampleArguments
    comptime Outputs = DenseSampleOutputs
    comptime Result = DenseDraws[Self.origin]
    comptime symbol: StaticString = "usearch_sequence_sample"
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
        return library.symbols().sequence_sample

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
struct _SequenceSearchCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_sequence_search`, which uses the arena its matches land in."""

    comptime Arguments = SequenceSearchArguments
    comptime Outputs = MatchesViewArguments
    comptime Result = Matches[Self.origin]
    comptime symbol: StaticString = "usearch_sequence_search"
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
        return library.symbols().sequence_search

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
struct _SequenceSaveCall(Call):
    """The crossing of `usearch_sequence_save`."""

    comptime Arguments = DenseSaveArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_sequence_save"
    var path: BytesView[ImmUntrackedOrigin]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_save

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, self.path, ProgressArguments()}

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _SequenceSaveBufferCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_sequence_save_buffer`, which uses the arena the monolith lands in."""

    comptime Arguments = DenseSaveBufferArguments
    comptime Outputs = DenseSaveBufferOutputs
    comptime Result = Monolith[Self.origin]
    comptime symbol: StaticString = "usearch_sequence_save_buffer"
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_save_buffer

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
struct _SequenceCursorNextCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_sequence_cursor_next`, which uses the arena its batch lands in."""

    comptime Arguments = DenseCursorNextArguments
    comptime Outputs = DenseCursorNextOutputs
    comptime Result = DenseBatch[Self.origin]
    comptime symbol: StaticString = "usearch_sequence_cursor_next"
    var cursor: Address
    var links: Bool
    var wanted: Int
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().sequence_cursor_next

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


struct SequenceIndex(Movable, SequenceVerbs):
    """A sequence index, released when it goes out of scope.

    Insertions and searches overlap freely on one handle, as on a dense one. Verbs called on the
    index run on the calling thread; `index.on(executor)` runs the same verbs blocking on an
    executor, and `index.deferred(executor)` submits them there.
    """

    var shared: ArcPointer[_Opened]
    """The `usearch_sequence_index_t` and its engine, refcounted so the last holder frees the index."""

    # region Lifetime

    def __init__(out self, *, library: Library, address: Address):
        """Adopts a handle the engine just created.

        Args:
            library: The loaded engine the handle was created through, and is freed through.
            address: A `usearch_sequence_index_t` whose lifetime this index takes over.
        """
        self.shared = ArcPointer(_Opened(library, address, library.symbols().sequence_free))

    @staticmethod
    def init_ram[
        similarities_origin: ImmOrigin, ram_origin: ImmOrigin, //
    ](
        library: Library,
        options: SequenceOptions[similarities_origin] = SequenceOptions(),
        ram: RAMOptions[ram_origin] = RAMOptions(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Initializes an empty, mutable index in host memory. Calls `usearch_sequence_init_ram`.

        Parameters:
            similarities_origin: The options' viewed similarities, inferred from the argument.
            ram_origin: The placement's viewed domain array, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            options: The metric and its costs; read only during this call.
            ram: The memory domains to place one shard on apiece.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index.

        Raises:
            `Error` with `CONFIG_MISMATCH` for costs no metric reads, or `SHAPE_MISMATCH` for a short table.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        var costs = stack_allocation[1, SequenceCostsArguments]()
        _cross(
            SequenceInitRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                options.metric,
                _pass_costs(options.costs, costs.unsafe_origin_cast[MutAnyOrigin]()),
                options.connectivity,
                options.sketch_bytes,
                options.values_per_key,
                ram.arguments(),
                cpu_class_ceiling,
                c_size_t(shard_capacity),
                c_size_t(0),
            ),
            library.symbols().sequence_init_ram,
        )
        library._check(written_in(outcome), "usearch_sequence_init_ram")
        return Self(library=library, address=written_in(created))

    @staticmethod
    def init_vram[
        similarities_origin: ImmOrigin, vram_origin: ImmOrigin, //
    ](
        library: Library,
        options: SequenceOptions[similarities_origin] = SequenceOptions(),
        vram: VRAMOptions[vram_origin] = VRAMOptions(),
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Initializes an empty, mutable index in device memory. Calls `usearch_sequence_init_vram`.

        Parameters:
            similarities_origin: The options' viewed similarities, inferred from the argument.
            vram_origin: The placement's viewed device array, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            options: The metric and its costs; read only during this call.
            vram: The device to place the index on.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index.

        Raises:
            `Error` if the kind is refused, or no device can be selected or claimed.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        var costs = stack_allocation[1, SequenceCostsArguments]()
        _cross(
            SequenceInitVRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                options.metric,
                _pass_costs(options.costs, costs.unsafe_origin_cast[MutAnyOrigin]()),
                options.connectivity,
                options.sketch_bytes,
                options.values_per_key,
                vram.arguments(),
                gpu_class_ceiling,
                c_size_t(shard_capacity),
            ),
            library.symbols().sequence_init_vram,
        )
        library._check(written_in(outcome), "usearch_sequence_init_vram")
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
        sketch_bytes: Int = 0,
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a checkpoint into a new, mutable index in host memory. Calls `usearch_sequence_load_ram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            ram_origin: The placement's viewed domain array, inferred from the argument.

        Args:
            executor: The executor the read fans out over; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            ram: The memory domains to place the parts on.
            values_per_key: Upper bound on entries sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            sketch_bytes: Bytes of the sketch written afresh in front of each sequence, a multiple of
                four; zero keeps the checkpoint's.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the checkpoint cannot be read or decoded.
        """
        return Self._load_ram(
            executor,
            executor.shared[].library.symbols().sequence_load_ram,
            BytesView.of(path).arguments(),
            ram.arguments(),
            values_per_key,
            connectivity,
            sketch_bytes,
            cpu_class_ceiling,
            shard_capacity,
            "usearch_sequence_load_ram",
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
        sketch_bytes: Int = 0,
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a monolith from a memory buffer into a new, mutable index in host memory.
        Calls `usearch_sequence_load_ram_buffer`.

        Parameters:
            buffer_origin: The source bytes' origin, inferred from the argument.
            ram_origin: The placement's viewed domain array, inferred from the argument.

        Args:
            executor: The executor the copy fans out over; it also supplies its queues.
            buffer: Source holding one serialized monolith.
            ram: The memory domains to place shards on; the monolith lands whole on the first.
            values_per_key: Upper bound on entries sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            sketch_bytes: Bytes of the sketch written afresh in front of each sequence, a multiple of
                four; zero keeps the checkpoint's.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the bytes cannot be decoded.
        """
        return Self._load_ram(
            executor,
            executor.shared[].library.symbols().sequence_load_ram_buffer,
            BytesView.of(buffer).arguments(),
            ram.arguments(),
            values_per_key,
            connectivity,
            sketch_bytes,
            cpu_class_ceiling,
            shard_capacity,
            "usearch_sequence_load_ram_buffer",
        )

    @staticmethod
    def _load_ram(
        executor: Executor,
        verb: SequenceLoadRAM,
        source: BytesView[ImmUntrackedOrigin],
        ram: RAMOptions[ImmUntrackedOrigin],
        values_per_key: Int,
        connectivity: Int,
        sketch_bytes: Int,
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
            SequenceLoadRAMArguments(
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
                c_size_t(sketch_bytes),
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
        sketch_bytes: Int = 0,
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a checkpoint into a new, mutable index in device memory. Calls `usearch_sequence_load_vram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            vram_origin: The placement's viewed device array, inferred from the argument.

        Args:
            executor: The executor the upload runs on; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            vram: The device to place the index on.
            values_per_key: Upper bound on entries sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            sketch_bytes: Bytes of the sketch written afresh in front of each sequence, a multiple of
                four; zero keeps the checkpoint's.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the checkpoint cannot be read, or a device cannot hold it.
        """
        return Self._load_vram(
            executor,
            executor.shared[].library.symbols().sequence_load_vram,
            BytesView.of(path).arguments(),
            vram.arguments(),
            values_per_key,
            connectivity,
            sketch_bytes,
            gpu_class_ceiling,
            shard_capacity,
            "usearch_sequence_load_vram",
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
        sketch_bytes: Int = 0,
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a monolith from a memory buffer into a new, mutable index in device memory.
        Calls `usearch_sequence_load_vram_buffer`.

        Parameters:
            buffer_origin: The source bytes' origin, inferred from the argument.
            vram_origin: The placement's viewed device array, inferred from the argument.

        Args:
            executor: The executor the upload runs on; it also supplies its queues.
            buffer: Source holding one serialized monolith.
            vram: The device to place the index on.
            values_per_key: Upper bound on entries sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            sketch_bytes: Bytes of the sketch written afresh in front of each sequence, a multiple of
                four; zero keeps the checkpoint's.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the bytes cannot be decoded, or a device cannot hold them.
        """
        return Self._load_vram(
            executor,
            executor.shared[].library.symbols().sequence_load_vram_buffer,
            BytesView.of(buffer).arguments(),
            vram.arguments(),
            values_per_key,
            connectivity,
            sketch_bytes,
            gpu_class_ceiling,
            shard_capacity,
            "usearch_sequence_load_vram_buffer",
        )

    @staticmethod
    def _load_vram(
        executor: Executor,
        verb: SequenceLoadVRAM,
        source: BytesView[ImmUntrackedOrigin],
        vram: VRAMOptions[ImmUntrackedOrigin],
        values_per_key: Int,
        connectivity: Int,
        sketch_bytes: Int,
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
            SequenceLoadVRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                executor.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.BLOCKING,
                source,
                vram,
                gpu_class_ceiling,
                c_size_t(shard_capacity),
                c_size_t(connectivity),
                c_size_t(sketch_bytes),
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
        library: Library,
        path: StringSpan[path_origin],
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
    ) raises Error -> Self:
        """Serves a checkpoint in place through a memory mapping, as a read-only index.
        Calls `usearch_sequence_view_ram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.

        Returns:
            The read-only index.

        Raises:
            `Error` with `UNSUPPORTED` where the engine serves no mapped sequence index.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            SequenceViewRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                BytesView.of(path).arguments(),
                cpu_class_ceiling,
            ),
            library.symbols().sequence_view_ram,
        )
        library._check(written_in(outcome), "usearch_sequence_view_ram")
        return Self(library=library, address=written_in(created))

    @staticmethod
    def view_nvme[
        path_origin: ImmOrigin, nvme_origin: ImmOrigin, //
    ](
        executor: Executor,
        path: StringSpan[path_origin],
        nvme: NVMEOptions[nvme_origin] = NVMEOptions(),
        sketch_bytes: Int = 0,
        key_table_limit: Int = 0,
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
    ) raises Error -> Self:
        """Serves a checkpoint in place from NVMe drives, read through the executor's rings.
        Calls `usearch_sequence_view_nvme`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            nvme_origin: The options' viewed path array, inferred from the argument.

        Args:
            executor: The NVMe executor whose rings read the checkpoint; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            nvme: The devices the parts are served from; naming none serves each where it points.
            sketch_bytes: Bytes of the sketch each fetched sequence is sketched into, a multiple of
                four; zero keeps the checkpoint's.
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
            SequenceViewNVMEArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                executor.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.BLOCKING,
                BytesView.of(path).arguments(),
                nvme.arguments(),
                cpu_class_ceiling,
                c_size_t(sketch_bytes),
                c_size_t(key_table_limit),
            ),
            executor.shared[].library.symbols().sequence_view_nvme,
        )
        executor.shared[].library._check(written_in(outcome), "usearch_sequence_view_nvme")
        return Self(library=executor.shared[].library, address=written_in(created))

    # endregion Lifetime

    # region Receivers

    def on(ref self, ref executor: Executor) -> SequenceIndexOn[ImmOrigin(origin_of(self, executor))]:
        """The same verbs, blocking on `executor`, refused while another call holds it. Binding-only.

        Args:
            executor: The executor every verb runs on; its kind must match the handle's residency.

        Returns:
            A receiver viewing both, which neither may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return SequenceIndexOn[combined](
            Pointer[SequenceIndex, combined](to=self),
            executor.shared,
        )

    def deferred(ref self, ref executor: Executor) -> SequenceIndexDeferredOn[ImmOrigin(origin_of(self, executor))]:
        """The same verbs, each submitted to `executor` and answering a `Deferred` at once. Binding-only.

        Args:
            executor: The executor every verb is submitted to; its kind must match the handle's residency.

        Returns:
            A receiver viewing both, which neither it nor any `Deferred` it answers may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return SequenceIndexDeferredOn[combined](
            Pointer[SequenceIndex, combined](to=self),
            executor.shared,
        )

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` on the calling thread."""
        return _block(self.shared[].library, call^, self.shared[].address, NULL_ADDRESS)

    def cursor(ref self) raises Error -> SequenceCursor[ImmOrigin(origin_of(self))]:
        """Opens a walk over every entry as stored, its pulls on the calling thread.
        Calls `usearch_sequence_cursor_init`.

        Returns:
            The cursor, which uses the index and cannot outlive it.

        Raises:
            `Error` if the index is closed or the cursor finds no memory.
        """
        return SequenceCursor[ImmOrigin(origin_of(self))](self.shared, 0, None)

    def cursor[
        starts_origin: ImmOrigin, //
    ](ref self, starts: Span[Key, starts_origin]) raises Error -> SequenceCursor[ImmOrigin(origin_of(self))]:
        """Opens a walk from `starts`, its pulls on the calling thread. Calls `usearch_sequence_cursor_init`.

        Parameters:
            starts_origin: The start keys' origin, inferred from the argument.

        Args:
            starts: The keys to walk from, the walk yielding their entries first.

        Returns:
            The cursor, which uses the index and cannot outlive it.

        Raises:
            `Error` if the index is closed or the cursor finds no memory.
        """
        return SequenceCursor[ImmOrigin(origin_of(self))](
            self.shared,
            len(starts),
            starts.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
        )

    # endregion Receivers


trait SequenceVerbs:
    """The verbs every blocking receiver offers - the index on the calling thread, and
    `index.on(executor)` on an executor - each written once over the receiver's `_route`."""

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` to its final status on this receiver's executor and answers its result."""
        ...

    def reserve(self, entries: Int, payload_bytes: Int = 0) raises Error:
        """Reserves room for incoming entries ahead of insertion. Calls `usearch_sequence_reserve`.

        Args:
            entries: The desired total capacity in entries, including the current size.
            payload_bytes: The desired total bytes of sequences; zero reserves none ahead.

        Raises:
            `Error` if the reservation cannot be satisfied.
        """
        _ = self._route(_SequenceReserveCall(entries, payload_bytes))

    def clear(self) raises Error:
        """Erases every entry, keeping the reserved capacity and the frozen kind. Calls `usearch_sequence_clear`.

        Raises:
            `Error` with `READ_ONLY` if the handle serves its checkpoint in place.
        """
        _ = self._route(_SequenceClearCall())

    def describe(self) raises Error -> SequenceIndexDescription:
        """Reports the frozen metadata and the current counters in one call. Calls `usearch_sequence_describe`.

        Returns:
            The description.

        Raises:
            `Error` if the engine refuses the query.
        """
        return self._route(_SequenceDescribeCall())

    def insert[
        keys_origin: ImmOrigin, sequences_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        keys: Span[Key, keys_origin],
        sequences: TapeView[sequences_origin],
        config: DenseInsertConfig[progress_origin, stats_origin] = DenseInsertConfig(),
    ) raises Error:
        """Adds a tape of sequences under their keys, all or nothing. Calls `usearch_sequence_insert`.

        Parameters:
            keys_origin: The key run's origin, inferred from the argument.
            sequences_origin: The tape's origin, inferred with it.
            progress_origin: The passed progress handler's state, inferred with it.
            stats_origin: The passed telemetry slot's origin, inferred with it.

        Args:
            keys: One key per sequence; keys need not be unique.
            sequences: The sequences to insert, a tape of bytes.
            config: The breadth of the candidates and the telemetry slot.

        Raises:
            `Error` with `SHAPE_MISMATCH` when the keys and sequences differ in count, `OVERFLOW` past
            `values_per_key`, or `READ_ONLY` for a view.
        """
        _ = self._route(_insert_call(keys, sequences, config))

    def refine[
        progress_origin: MutOrigin,
        stats_origin: MutOrigin,
        plan_origin: MutOrigin,
        phase_origin: MutOrigin,
        index_origin: ImmOrigin,
        //,
    ](
        self,
        config: SequenceRefineConfig[
            progress_origin, stats_origin, plan_origin, phase_origin, index_origin
        ] = SequenceRefineConfig(),
    ) raises Error -> DenseRefineReport:
        """Runs one round over the whole graph, healing islands and re-stitching neighborhoods, or
        continues `config.plan`. Calls `usearch_sequence_refine`.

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

    def refine_plan_finish(self, plan: SequenceRefinePlan[_]) raises Error -> DenseRefineReport:
        """Closes a refine plan and reopens the index; a refused call leaves the plan live for another try.
        Calls `usearch_sequence_refine_plan_finish`.

        Args:
            plan: The plan a refine on this index and executor opened.

        Returns:
            What the whole plan did to the graph.

        Raises:
            `Error` with `INVALID_ARGUMENT` for a finished plan, and `UNINITIALIZED` for one no refine
            opened.
        """
        return self._route(_SequenceRefinePlanFinishCall(plan.handle.address))

    def health(self) raises Error -> DenseReachability:
        """Measures how much of the graph a search reaches from the root. Calls `usearch_sequence_health`.

        Returns:
            The audit; entries it misses stay unfound until a `refine` re-links them.

        Raises:
            `Error` if the engine refuses the audit.
        """
        return self._route(_SequenceHealthCall())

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
        a shown or earlier draw and placed in three dimensions. Calls `usearch_sequence_sample`.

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
        """Finds the `wanted` nearest entries of every query sequence, writing the matches in a passed
        arena. Calls `usearch_sequence_search`.

        Parameters:
            queries_origin: The query tape's origin, inferred from the argument.
            predicate_origin: The passed predicate's state, inferred with it.
            progress_origin: The passed progress handler's state, inferred with it.
            stats_origin: The passed telemetry slot's origin, inferred with it.

        Args:
            queries: The query sequences, a tape of bytes.
            wanted: Matches per query - the "k"; zero lands only the counts.
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.
            config: The breadth of the candidates, the predicate, and the telemetry slot.

        Returns:
            Every query's matches, nearest first, read in place from the arena.

        Raises:
            `Error` if the engine refuses the search, or a predicate is passed to a VRAM handle.
        """
        return self._route(_search_call[ImmOrigin(origin_of(arena))](queries, wanted, arena._handle, config))

    def count(self, key: Key) raises Error -> SequenceKeyStats:
        """How many entries one key holds, and their byte lengths. Calls `usearch_sequence_count`.

        Args:
            key: The key whose entries are counted.

        Returns:
            The entries under the key, their total and their largest byte length.

        Raises:
            `Error` if the engine refuses the query.
        """
        return self._route(_SequenceCountCall(key))

    def get(self, key: Key, mut arena: Arena) raises Error -> TapeEntries[DType.uint8, ImmOrigin(origin_of(arena))]:
        """Exports every sequence stored under one key into a passed arena, in insertion order.
        Calls `usearch_sequence_get`.

        Args:
            key: The key whose entries are exported.
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.

        Returns:
            The sequences, read in place from the arena; none when the key is absent.

        Raises:
            `Error` if the engine refuses the export.
        """
        return self._route(_SequenceGetCall[ImmOrigin(origin_of(arena))](key, arena._handle))

    def save[path_origin: ImmOrigin, //](self, path: StringSpan[path_origin]) raises Error:
        """Writes a checkpoint, the path extension picking the layout. Calls `usearch_sequence_save`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.

        Args:
            path: Destination path, whose extension picks the layout.

        Raises:
            `Error` if the destination cannot be written, or `UNSUPPORTED` for an NVMe view.
        """
        _ = self._route(_SequenceSaveCall(BytesView.of(path).arguments()))

    def save_buffer(self, mut arena: Arena) raises Error -> Monolith[ImmOrigin(origin_of(arena))]:
        """Serializes the index as one monolith into a passed arena. Calls `usearch_sequence_save_buffer`.

        Args:
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.

        Returns:
            The monolith, read in place from the arena.

        Raises:
            `Error` if the engine refuses the write.
        """
        return self._route(_SequenceSaveBufferCall[ImmOrigin(origin_of(arena))](arena._handle))


struct SequenceIndexOn[origin: ImmOrigin](ImplicitlyCopyable, SequenceVerbs):
    """An index bound to the executor its verbs block on, as `index.on(executor)` answers it. Binding-only.

    Parameters:
        origin: The index and the executor, which this receiver views.
    """

    var index: Pointer[SequenceIndex, Self.origin]
    """The index every verb addresses."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every verb runs on, freed only after the receiver."""

    def __init__(out self, index: Pointer[SequenceIndex, Self.origin], executor: ArcPointer[_Spawned]):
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


def _refine_call(config: SequenceRefineConfig[...]) -> _SequenceRefineCall:
    """Lowers a refinement's passed slots into its crossing."""
    return _SequenceRefineCall(
        RefineOptionsArguments(c_size_t(config.expansion_factor), c_size_t(config.memory_limit)),
        config.progress.arguments(),
        _slot(config.stats),
        _slot(Optional(Pointer(to=config.plan.value()[].handle))) if config.plan else None,
        _slot(config.phase),
    )


def _insert_call[
    keys_origin: ImmOrigin, sequences_origin: ImmOrigin
](
    keys: Span[Key, keys_origin],
    sequences: TapeView[sequences_origin],
    config: DenseInsertConfig[...],
) -> _SequenceInsertCall:
    """Lowers an insertion's viewed inputs into its crossing."""
    return _SequenceInsertCall(
        KeysView.of(keys).arguments(),
        len(keys),
        sequences.view,
        sequences.entries,
        config.expansion_factor,
        config.progress.arguments(),
        _slot(config.stats),
    )


def _sample_call[
    origin: ImmOrigin
](wanted: Int, arena: ArenaHandle, config: DenseSampleConfig[...]) -> _SequenceSampleCall[origin]:
    """Lowers a sample's viewed inputs into its crossing."""
    return _SequenceSampleCall[origin](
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
) -> _SequenceSearchCall[origin]:
    """Lowers a search's viewed inputs into its crossing."""
    return _SequenceSearchCall[origin](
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


struct SequenceIndexDeferredOn[origin: ImmOrigin](ImplicitlyCopyable):
    """An index bound to the executor its verbs are submitted to, as `index.deferred(executor)` answers
    it: every verb answers a `Deferred` at once. Binding-only.

    Parameters:
        origin: The index and the executor, which this receiver views.
    """

    var index: Pointer[SequenceIndex, Self.origin]
    """The index every verb addresses."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every verb is submitted to, freed only after the receiver."""

    def __init__(out self, index: Pointer[SequenceIndex, Self.origin], executor: ArcPointer[_Spawned]):
        """Binds an index to an executor.

        Args:
            index: The index every verb addresses.
            executor: The `usearch_executor_t` every verb is submitted to.
        """
        self.index = index
        self.executor = executor

    def reserve(self, entries: Int, payload_bytes: Int = 0) -> Deferred[_SequenceReserveCall, Self.origin]:
        """Submits `SequenceVerbs.reserve`. Calls `usearch_sequence_reserve`."""
        return {
            self.index[].shared[].library,
            _SequenceReserveCall(entries, payload_bytes),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def clear(self) -> Deferred[_SequenceClearCall, Self.origin]:
        """Submits `SequenceVerbs.clear`. Calls `usearch_sequence_clear`."""
        return {
            self.index[].shared[].library,
            _SequenceClearCall(),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def describe(self) -> Deferred[_SequenceDescribeCall, Self.origin]:
        """Submits `SequenceVerbs.describe`. Calls `usearch_sequence_describe`."""
        return {
            self.index[].shared[].library,
            _SequenceDescribeCall(),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def insert[
        keys_origin: ImmOrigin, sequences_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        keys: Span[Key, keys_origin],
        sequences: TapeView[sequences_origin],
        config: DenseInsertConfig[progress_origin, stats_origin] = DenseInsertConfig(),
    ) -> Deferred[
        _SequenceInsertCall,
        ImmOrigin(
            origin_of(
                _anchor[Self.origin](),
                _anchor[keys_origin](),
                _anchor[sequences_origin](),
                _anchor[progress_origin](),
                _anchor[stats_origin](),
            )
        ),
    ]:
        """Submits `SequenceVerbs.insert`; the keys, tape and telemetry slot must stay allocated and unchanged until final.
        Calls `usearch_sequence_insert`."""
        return {
            self.index[].shared[].library,
            _insert_call(keys, sequences, config),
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
        config: SequenceRefineConfig[
            progress_origin, stats_origin, plan_origin, phase_origin, index_origin
        ] = SequenceRefineConfig(),
    ) -> Deferred[
        _SequenceRefineCall,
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
        """Submits `SequenceVerbs.refine`; the telemetry, plan and phase slots must stay allocated and unchanged until final.
        Calls `usearch_sequence_refine`."""
        return {
            self.index[].shared[].library,
            _refine_call(config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def refine_plan_finish(
        self, ref plan: SequenceRefinePlan[_]
    ) -> Deferred[_SequenceRefinePlanFinishCall, ImmOrigin(origin_of(_anchor[Self.origin](), plan))]:
        """Submits `SequenceVerbs.refine_plan_finish`. Calls `usearch_sequence_refine_plan_finish`."""
        return {
            self.index[].shared[].library,
            _SequenceRefinePlanFinishCall(plan.handle.address),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def health(self) -> Deferred[_SequenceHealthCall, Self.origin]:
        """Submits `SequenceVerbs.health`. Calls `usearch_sequence_health`."""
        return {
            self.index[].shared[].library,
            _SequenceHealthCall(),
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
        _SequenceSampleCall[ImmOrigin(origin_of(arena))],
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
        """Submits `SequenceVerbs.sample`; the shown keys, focus and arena must stay allocated and unchanged until final.
        Calls `usearch_sequence_sample`."""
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
        _SequenceSearchCall[ImmOrigin(origin_of(arena))],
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
        """Submits `SequenceVerbs.search`; the queries, telemetry slot and arena must stay allocated and unchanged until final.
        Calls `usearch_sequence_search`."""
        return {
            self.index[].shared[].library,
            _search_call[ImmOrigin(origin_of(arena))](queries, wanted, arena._handle, config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def count(self, key: Key) -> Deferred[_SequenceCountCall, Self.origin]:
        """Submits `SequenceVerbs.count`. Calls `usearch_sequence_count`."""
        return {
            self.index[].shared[].library,
            _SequenceCountCall(key),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def get(self, key: Key, mut arena: Arena) -> Deferred[_SequenceGetCall[ImmOrigin(origin_of(arena))], Self.origin]:
        """Submits `SequenceVerbs.get`; the arena must stay allocated and unchanged until final. Calls `usearch_sequence_get`.
        """
        return {
            self.index[].shared[].library,
            _SequenceGetCall[ImmOrigin(origin_of(arena))](key, arena._handle),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def save[
        path_origin: ImmOrigin, //
    ](self, path: StringSpan[path_origin]) -> Deferred[
        _SequenceSaveCall, ImmOrigin(origin_of(_anchor[Self.origin](), _anchor[path_origin]()))
    ]:
        """Submits `SequenceVerbs.save`; the path must stay allocated and unchanged until final. Calls `usearch_sequence_save`.
        """
        return {
            self.index[].shared[].library,
            _SequenceSaveCall(BytesView.of(path).arguments()),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def save_buffer(
        self, mut arena: Arena
    ) -> Deferred[_SequenceSaveBufferCall[ImmOrigin(origin_of(arena))], Self.origin]:
        """Submits `SequenceVerbs.save_buffer`; the arena must stay allocated and unchanged until final.
        Calls `usearch_sequence_save_buffer`."""
        return {
            self.index[].shared[].library,
            _SequenceSaveBufferCall[ImmOrigin(origin_of(arena))](arena._handle),
            self.index[].shared[].address,
            self.executor[].address,
        }


struct SequenceCursor[origin: ImmOrigin]:
    """A walk over the index contents - `usearch_sequence_cursor_t`.

    Export, migration, and visualization feed off it. It uses the index, so the index cannot be
    released while it lives, and it keeps no executor: its pulls run on the calling thread, or
    block on the executor `on` names for each of them.

    Parameters:
        origin: The index, which the cursor views.
    """

    var index: ArcPointer[_Opened]
    """The `usearch_sequence_index_t` the cursor was opened on, which every pull names again, freed only after it."""
    var address: Address
    """The `usearch_sequence_cursor_t` this struct owns."""

    def __init__(
        out self,
        index: ArcPointer[_Opened],
        starts_count: Int,
        starts: Optional[Pointer[Key, ImmUntrackedOrigin]],
    ) raises Error:
        """Opens a cursor over `index`. Calls `usearch_sequence_cursor_init`.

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
            index[].library.symbols().sequence_cursor_init,
        )
        index[].library._check(written_in(outcome), "usearch_sequence_cursor_init")
        self.index = index
        self.address = written_in(created)

    def __deinit__(deinit self):
        """Releases the cursor, then lets go of the index. Calls `usearch_sequence_cursor_free`."""
        self.index[].library.symbols().sequence_cursor_free(self.address)
        _ = self.index^

    def next_keys(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena, skipping their links.
        Calls `usearch_sequence_cursor_next`.

        Args:
            wanted: The upper bound on keys this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self._next(
            _SequenceCursorNextCall[ImmOrigin(origin_of(arena))](self.address, False, wanted, arena._handle),
            NULL_ADDRESS,
        )

    def next_links(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena, each with the keys it links to.
        Calls `usearch_sequence_cursor_next`.

        Args:
            wanted: The upper bound on entries this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys and their links, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self._next(
            _SequenceCursorNextCall[ImmOrigin(origin_of(arena))](self.address, True, wanted, arena._handle),
            NULL_ADDRESS,
        )

    def on(ref self, ref executor: Executor) -> SequenceCursorOn[Self.origin, ImmOrigin(origin_of(self, executor))]:
        """The receiver whose pulls block on `executor`, named again for every pull. Binding-only.

        Args:
            executor: The executor every pull runs on; its kind must match the index's residency.

        Returns:
            A receiver viewing the cursor and the executor, which neither may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return SequenceCursorOn[Self.origin, combined](
            Pointer[SequenceCursor[Self.origin], combined](to=self),
            executor.shared,
        )

    def _next[C: Call](self, var call: C, executor: Address) raises Error -> C.Result:
        """One blocking pull on `executor`, or on the calling thread for `NULL_ADDRESS`."""
        return _block(self.index[].library, call^, self.index[].address, executor)


struct SequenceCursorOn[cursor_origin: ImmOrigin, origin: ImmOrigin]:
    """A cursor's pulls blocking on one executor, as `SequenceCursor.on` makes them. Binding-only.

    Parameters:
        cursor_origin: The index the cursor views.
        origin: The cursor and the executor, which this receiver views.
    """

    var cursor: Pointer[SequenceCursor[Self.cursor_origin], Self.origin]
    """The cursor every pull advances."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every pull runs on, freed only after the receiver."""

    def __init__(
        out self, cursor: Pointer[SequenceCursor[Self.cursor_origin], Self.origin], executor: ArcPointer[_Spawned]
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
        links. Calls `usearch_sequence_cursor_next`.

        Args:
            wanted: The upper bound on keys this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self.cursor[]._next(
            _SequenceCursorNextCall[ImmOrigin(origin_of(arena))](self.cursor[].address, False, wanted, arena._handle),
            self.executor[].address,
        )

    def next_links(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena on the bound executor, each with the
        keys it links to. Calls `usearch_sequence_cursor_next`.

        Args:
            wanted: The upper bound on entries this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys and their links, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self.cursor[]._next(
            _SequenceCursorNextCall[ImmOrigin(origin_of(arena))](self.cursor[].address, True, wanted, arena._handle),
            self.executor[].address,
        )


# endregion Index

# region Reshard


def sequence_reshard[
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
    sources: Span[SequenceIndex, sources_origin],
    targets: Span[SequenceIndex, targets_origin],
    config: SequenceReshardConfig[
        progress_origin, stats_origin, plan_origin, phase_origin, indexes_origin
    ] = SequenceReshardConfig(),
) raises Error -> DenseRefineReport:
    """Moves the entries of `sources` into `targets`, keeping their links, then runs a round on every
    target that took entries. Calls `usearch_sequence_reshard`.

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
        executor.shared[].library,
        _SequenceReshardCall(sources, targets, config),
        NULL_ADDRESS,
        executor.shared[].address,
    )


def sequence_reshard_deferred[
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
    sources: Span[SequenceIndex, sources_origin],
    targets: Span[SequenceIndex, targets_origin],
    config: SequenceReshardConfig[
        progress_origin, stats_origin, plan_origin, phase_origin, indexes_origin
    ] = SequenceReshardConfig(),
) -> Deferred[
    _SequenceReshardCall,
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
    """Submits `sequence_reshard` to `executor`, answering a `Deferred` at once; the indexes and slots
    must stay allocated and unchanged until final. Calls `usearch_sequence_reshard`."""
    return {
        executor.shared[].library,
        _SequenceReshardCall(sources, targets, config),
        NULL_ADDRESS,
        executor.shared[].address,
    }


def sequence_reshard_plan_finish(executor: Executor, plan: SequenceReshardPlan[_]) raises Error -> DenseRefineReport:
    """Closes a reshard plan and reopens every index it names; a refused call leaves the plan live for
    another try.
    Calls `usearch_sequence_reshard_plan_finish`.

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
        _SequenceReshardPlanFinishCall(plan.handle.address),
        NULL_ADDRESS,
        executor.shared[].address,
    )


def sequence_reshard_plan_finish_deferred(
    ref executor: Executor, ref plan: SequenceReshardPlan[_]
) -> Deferred[_SequenceReshardPlanFinishCall, ImmOrigin(origin_of(executor, plan))]:
    """Submits `sequence_reshard_plan_finish` to `executor`, answering a `Deferred` at once.
    Calls `usearch_sequence_reshard_plan_finish`."""
    return {
        executor.shared[].library,
        _SequenceReshardPlanFinishCall(plan.handle.address),
        NULL_ADDRESS,
        executor.shared[].address,
    }


# endregion Reshard

# region Metadata


def _read_metadata(
    executor: Executor, verb: SequenceMetadataRead, source: BytesView[ImmUntrackedOrigin], detail: StaticString
) raises Error -> SequenceMetadata:
    """The path and buffer forms share one argument layout, differing only in the verb."""
    var described = stack_allocation[1, SequenceMetadata]()
    described[unsafe_offset=0] = SequenceMetadata()
    var outcome = stack_allocation[1, Outcome]()
    outcome[unsafe_offset=0] = Outcome()
    _cross(
        SequenceMetadataReadArguments(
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


def sequence_metadata_read[
    path_origin: ImmOrigin, //
](executor: Executor, path: StringSpan[path_origin]) raises Error -> SequenceMetadata:
    """Reads a checkpoint's kind and connectivity without loading it. Calls `usearch_sequence_metadata_read`.

    Parameters:
        path_origin: The path bytes' origin, inferred from the argument.

    Args:
        executor: The executor the read runs on; it also supplies its queues.
        path: The manifest of a sharded checkpoint, or a single monolith.

    Returns:
        The kind and connectivity the checkpoint froze.

    Raises:
        `Error` if the checkpoint cannot be opened or its header cannot be decoded.
    """
    return _read_metadata(
        executor,
        executor.shared[].library.symbols().sequence_metadata_read,
        BytesView.of(path).arguments(),
        "usearch_sequence_metadata_read",
    )


def sequence_metadata_read_buffer[
    buffer_origin: ImmOrigin, //
](executor: Executor, buffer: Span[UInt8, buffer_origin]) raises Error -> SequenceMetadata:
    """Reads a serialized monolith's kind and connectivity without loading it.
    Calls `usearch_sequence_metadata_read_buffer`.

    Parameters:
        buffer_origin: The source bytes' origin, inferred from the argument.

    Args:
        executor: The executor the read runs on; it also supplies its queues.
        buffer: Source holding one serialized monolith.

    Returns:
        The kind and connectivity the monolith froze.

    Raises:
        `Error` if the bytes cannot be decoded.
    """
    return _read_metadata(
        executor,
        executor.shared[].library.symbols().sequence_metadata_read_buffer,
        BytesView.of(buffer).arguments(),
        "usearch_sequence_metadata_read_buffer",
    )


# endregion Metadata
