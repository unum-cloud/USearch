"""Similarity search over observations on and above the Earth: the index, its receivers, and its cursor.

Photos, video frames, drone footage and sensor fixes arrive as `GeospatialObservation`s, the
library's own eleven doubles, so a span of them crosses with no copy. Scores are chord metres
between two positions, altitude included, and a relation narrows which entries count: `NEAR` widens
the radius by both positions' accuracies, `SEES` and `SEEN` test the view cones, and `VISIBLE` tests
a line of sight over the `GeospatialTerrain` the handle was built with.

The verbs mirror the dense ones, and so do the receivers: verbs on the index run on the calling
thread, `index.on(executor)` blocks on that executor, and `index.deferred(executor)` submits there
and answers a `Deferred` at once. The reports, the telemetry, the phases and the insert knobs are
the dense module's own, since the C interface shares them across every modality.

File: mojo/usearch/geospatial.mojo
Author: Ash Vardanian
Date: November 16, 2026
"""

from std.ffi import c_int, c_size_t
from std.math import nan
from std.memory import ArcPointer, stack_allocation
from std.sys.info import size_of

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
    Distance,
    Error,
    Executor,
    GPUClass,
    Key,
    KeyBytes,
    KeysView,
    LoadPath,
    Matches,
    MatchesTapeViewArguments,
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
    _in_arena,
    written_in,
)

# region Configuration


@fieldwise_init
struct GeospatialObservation(ImplicitlyCopyable):
    """One observation as devices record it - `usearch_geospatial_observation_t`: every field in its
    natural unit, and NaN wherever nothing was recorded.

    An unknown accuracy counts as exact, an unknown view as looking everywhere without limit, and an
    unknown time as always, so a missing field only ever widens the tests that read it.
    """

    var latitude_degrees: Float64
    """Degrees north on WGS-84, south negative."""
    var longitude_degrees: Float64
    """Degrees east on WGS-84, west negative."""
    var altitude_metres: Float64
    """Metres above the WGS-84 ellipsoid; NaN means on the ground."""
    var accuracy_metres: Float64
    """One standard deviation of the horizontal position, in metres."""
    var heading_degrees: Float64
    """Where the device looked, degrees clockwise from true north."""
    var pitch_degrees: Float64
    """Where the device looked, degrees above the horizon; NaN tests the heading alone."""
    var heading_accuracy_degrees: Float64
    """One standard deviation of the heading, in degrees."""
    var field_of_view_degrees: Float64
    """The full field of view, in degrees."""
    var range_metres: Float64
    """How far the device saw, in metres along the slant."""
    var begin_seconds: Float64
    """The first instant the observation covers, in Unix seconds; NaN makes it an instant at the end."""
    var end_seconds: Float64
    """The last instant the observation covers, in Unix seconds; NaN makes it an instant at the start."""

    def __init__(out self, latitude_degrees: Float64, longitude_degrees: Float64):
        """A position alone, every other field unrecorded. Binding-only.

        Args:
            latitude_degrees: Degrees north on WGS-84, south negative.
            longitude_degrees: Degrees east on WGS-84, west negative.
        """
        self.latitude_degrees = latitude_degrees
        self.longitude_degrees = longitude_degrees
        self.altitude_metres = nan[DType.float64]()
        self.accuracy_metres = nan[DType.float64]()
        self.heading_degrees = nan[DType.float64]()
        self.pitch_degrees = nan[DType.float64]()
        self.heading_accuracy_degrees = nan[DType.float64]()
        self.field_of_view_degrees = nan[DType.float64]()
        self.range_metres = nan[DType.float64]()
        self.begin_seconds = nan[DType.float64]()
        self.end_seconds = nan[DType.float64]()


@fieldwise_init
struct GeospatialRelation(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """Which entries count as matches of a query - `usearch_geospatial_relation_t`; the radius and the
    time window narrow every relation alike."""

    var code: c_int
    """The raw `usearch_geospatial_relation_t` value the ABI exchanges."""
    comptime UNKNOWN = Self(0)
    """No relation named - an unset field, refused by every query."""
    comptime NEAR = Self(1)
    """Within the radius, widened by three standard deviations of both positions combined."""
    comptime VISIBLE = Self(2)
    """Near, with a clear line of sight over the handle's terrain; refused by a handle without one."""
    comptime SEES = Self(3)
    """Near, and the entry's view cone holds the query: which cameras see this place."""
    comptime SEEN = Self(4)
    """Near, and the query's view cone holds the entry: what this camera sees."""


comptime TerrainCallback = def(c_size_t, c_size_t, c_size_t, c_size_t, Address, c_size_t, Address) thin abi("C") -> None
"""`usearch_geospatial_terrain_callback_t`: the first row and column, the rows and columns, the
heights and their row stride in bytes, and the state."""


def _terrain_trampoline[
    State: AnyType,
    fill: def(Int, Int, Int, Int, Span[Float32, MutUntrackedOrigin], Int, Pointer[State, MutAnyOrigin]) thin -> None,
](
    first_row: c_size_t,
    first_column: c_size_t,
    rows: c_size_t,
    columns: c_size_t,
    heights: Address,
    heights_stride: c_size_t,
    state: Address,
) abi("C"):
    """The C handler one Mojo fill compiles into, its window spanned again and its stride in heights."""
    var stride = Int(heights_stride) // size_of[Float32]()
    var length = 0 if rows == 0 else (Int(rows) - 1) * stride + Int(columns)
    fill(
        Int(first_row),
        Int(first_column),
        Int(rows),
        Int(columns),
        Span[Float32, MutUntrackedOrigin](
            unsafe_ptr=Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=heights), length=length
        ),
        stride,
        Pointer[State, MutAnyOrigin](unsafe_from_address=state),
    )


@fieldwise_init
struct GeospatialTerrainArguments(ImplicitlyCopyable):
    """`usearch_geospatial_terrain_t`, zeroed for none; the dataset `path`, which no residency reads
    yet, is always left empty."""

    var rows: c_size_t
    var columns: c_size_t
    var north_latitude_degrees: Float64
    var west_longitude_degrees: Float64
    var row_step_degrees: Float64
    var column_step_degrees: Float64
    var heights: Address
    var heights_stride: c_size_t
    var callback: Address
    var state: Address
    var path: Address
    var path_length: c_size_t

    def __init__(out self):
        """No terrain."""
        self.rows = c_size_t(0)
        self.columns = c_size_t(0)
        self.north_latitude_degrees = 0
        self.west_longitude_degrees = 0
        self.row_step_degrees = 0
        self.column_step_degrees = 0
        self.heights = NULL_ADDRESS
        self.heights_stride = c_size_t(0)
        self.callback = NULL_ADDRESS
        self.state = NULL_ADDRESS
        self.path = NULL_ADDRESS
        self.path_length = c_size_t(0)


@fieldwise_init
struct GeospatialTerrain[origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """The elevation every line of sight is tested over: a north-up grid of heights in metres above
    the WGS-84 ellipsoid, viewed whole or filled on demand, which the handle reads for as long as it
    lives. A checkpoint never holds it, so every load and view names it again.

    Parameters:
        origin: The viewed heights or fill state, named so they outlive the handle built over them.
    """

    var arguments: GeospatialTerrainArguments
    """The grid, its heights or its fill, as the engine reads them."""

    def __init__(out self):
        """No terrain, which refuses `VISIBLE`."""
        self.arguments = GeospatialTerrainArguments()

    @staticmethod
    def of[
        heights_origin: ImmOrigin, //
    ](
        rows: Int,
        columns: Int,
        north_latitude_degrees: Float64,
        west_longitude_degrees: Float64,
        row_step_degrees: Float64,
        column_step_degrees: Float64,
        heights: Span[Float32, heights_origin],
    ) raises Error -> GeospatialTerrain[heights_origin]:
        """Views a whole grid, row-major and packed. Binding-only.

        Parameters:
            heights_origin: The heights' origin, inferred from the argument.

        Args:
            rows: The grid's row count; rows run south from the north edge.
            columns: The grid's column count; columns run east from the west edge.
            north_latitude_degrees: The latitude of the centre of cell `[0, 0]`.
            west_longitude_degrees: The longitude of the centre of cell `[0, 0]`.
            row_step_degrees: The step between rows, positive.
            column_step_degrees: The step between columns, positive.
            heights: The `rows * columns` heights, in metres above the ellipsoid.

        Returns:
            The terrain every init, load and view takes.

        Raises:
            `Error` with `SHAPE_MISMATCH` unless there is one height per cell.
        """
        if len(heights) != rows * columns:
            raise Error(Status.SHAPE_MISMATCH, "GeospatialTerrain.of")
        var lowered = GeospatialTerrainArguments()
        lowered.rows = c_size_t(rows)
        lowered.columns = c_size_t(columns)
        lowered.north_latitude_degrees = north_latitude_degrees
        lowered.west_longitude_degrees = west_longitude_degrees
        lowered.row_step_degrees = row_step_degrees
        lowered.column_step_degrees = column_step_degrees
        lowered.heights = Int(heights.unsafe_ptr())
        return {lowered}

    @staticmethod
    def filled[
        State: AnyType,
        //,
        fill: def(
            Int, Int, Int, Int, Span[Float32, MutUntrackedOrigin], Int, Pointer[State, MutAnyOrigin]
        ) thin -> None,
    ](
        rows: Int,
        columns: Int,
        north_latitude_degrees: Float64,
        west_longitude_degrees: Float64,
        row_step_degrees: Float64,
        column_step_degrees: Float64,
        state: Pointer[State, MutAnyOrigin],
    ) -> GeospatialTerrain[ImmUntrackedOrigin]:
        """Fills windows of the grid on demand, through a Mojo handler called concurrently from the
        executor's threads; VRAM handles refuse it. Binding-only.

        Parameters:
            State: The handler's state, inferred from the argument.
            fill: Writes the heights of the window at its first row and column, `rows` by `columns`,
                rows a stride of heights apart; a cell left NaN never blocks a sight line.

        Args:
            rows: The grid's row count; rows run south from the north edge.
            columns: The grid's column count; columns run east from the west edge.
            north_latitude_degrees: The latitude of the centre of cell `[0, 0]`.
            west_longitude_degrees: The longitude of the centre of cell `[0, 0]`.
            row_step_degrees: The step between rows, positive.
            column_step_degrees: The step between columns, positive.
            state: What the handler reads; it must outlive every handle built over this terrain.

        Returns:
            The terrain every init, load and view takes.
        """
        var callback: TerrainCallback = _terrain_trampoline[State, fill]
        var lowered = GeospatialTerrainArguments()
        lowered.rows = c_size_t(rows)
        lowered.columns = c_size_t(columns)
        lowered.north_latitude_degrees = north_latitude_degrees
        lowered.west_longitude_degrees = west_longitude_degrees
        lowered.row_step_degrees = row_step_degrees
        lowered.column_step_degrees = column_step_degrees
        var address = Pointer(to=callback).unsafe_bitcast[Address]()
        lowered.callback = address[]
        lowered.state = Int(state)
        return {lowered}


@fieldwise_init
struct GeospatialOptions[terrain_origin: ImmOrigin = ImmUntrackedOrigin](ImplicitlyCopyable):
    """The terrain and graph an empty index freezes - what `usearch_geospatial_init_ram_t` and
    `usearch_geospatial_init_vram_t` share, without the placement each names its own way.

    Parameters:
        terrain_origin: The viewed terrain, inferred where one is named.
    """

    var terrain: GeospatialTerrain[Self.terrain_origin]
    """The elevation sight lines clear; none refuses `VISIBLE`."""
    var connectivity: c_size_t
    """The connections-per-node bound; zero derives to twelve."""
    var values_per_key: c_size_t
    """Upper bound on observations sharing one key; zero is unbounded."""

    def __init__(
        out self,
        terrain: GeospatialTerrain[Self.terrain_origin] = GeospatialTerrain[Self.terrain_origin](),
        connectivity: Int = 0,
        values_per_key: Int = 0,
    ):
        """Describes an index by its terrain, none unless told otherwise.

        Args:
            terrain: The elevation sight lines clear; none refuses `VISIBLE`.
            connectivity: The connections-per-node bound; zero derives to twelve.
            values_per_key: Upper bound on observations sharing one key; zero is unbounded.
        """
        self.terrain = terrain
        self.connectivity = c_size_t(connectivity)
        self.values_per_key = c_size_t(values_per_key)


@fieldwise_init
struct GeospatialMetadata(Defaultable, ImplicitlyCopyable):
    """The graph a checkpoint froze - `usearch_geospatial_metadata_t`, a pure output."""

    var connectivity: c_size_t
    """Connections per node the graph was built with."""

    def __init__(out self):
        """Names no graph, so an unwritten slot reads as an unanswered probe."""
        self.connectivity = c_size_t(0)


@fieldwise_init
struct GeospatialIndexDescription(Defaultable, ImplicitlyCopyable):
    """`usearch_geospatial_index_description_t`: a live index's frozen metadata and current counters."""

    var metadata: GeospatialMetadata
    """The frozen connectivity, as a checkpoint reports it."""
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
        self.metadata = GeospatialMetadata()
        self.size = c_size_t(0)
        self.capacity = c_size_t(0)
        self.memory_usage = c_size_t(0)
        self.cpu_class = CPUClass.UNKNOWN
        self.gpu_class = GPUClass.UNKNOWN
        self.shards_count = c_size_t(0)
        self.load_path = LoadPath.NONE


@fieldwise_init
struct GeospatialKeyStats(Defaultable, ImplicitlyCopyable):
    """What `count` reports for one key - `usearch_geospatial_key_stats_t`."""

    var entries: c_size_t
    """Observations stored under the key; zero means the index holds none."""

    def __init__(out self):
        """Zero, which is what a failed call leaves."""
        self.entries = c_size_t(0)


@fieldwise_init
struct GeospatialObservations[origin: ImmOrigin](Movable, Sized):
    """The observations `get` wrote into its arena, read in place.

    Parameters:
        origin: The arena the observations live in, held by this result.
    """

    var address: Address
    """The first observation, inside the arena."""
    var written: Int
    """Observations written; zero when the key is absent."""

    var viewing: ArenaRead
    """The arena the result reads and the generation the call that wrote it brought it to."""

    def __len__(self) -> Int:
        """The observations written.

        Returns:
            Zero when the key is absent.
        """
        return self.written

    def view(self) raises Error -> Span[GeospatialObservation, Self.origin]:
        """Every observation, within the rounding the index stores them at.

        Returns:
            The observations, viewed from the arena this result reads.
        """
        self.viewing.hold("GeospatialObservations.view")
        var viewed = _in_arena[GeospatialObservation, Self.origin](self.address, self.written)
        self.viewing.release()
        return viewed


@fieldwise_init
struct GeospatialMatches[origin: ImmOrigin](Movable):
    """The ragged output of `within` - `usearch_matches_tape_view_t` - read in place from its arena:
    `query_keys(i)` and `query_distances(i)` are the matches of query `i`.

    Parameters:
        origin: The arena the matches live in, held by this result.
    """

    var view: MatchesTapeViewArguments
    """The keys, distances and offsets, as the engine wrote them."""
    var queries: Int
    """Queries the call resolved."""
    var written: Int
    """Matches written across every query."""

    var viewing: ArenaRead
    """The arena the result reads and the generation the call that wrote it brought it to."""

    def offsets(self) raises Error -> Span[c_size_t, Self.origin]:
        """One more offset than queries, as Apache Arrow lays a ragged batch out.

        Returns:
            The offsets into `keys()` and `distances()`, viewed from the arena this result reads.
        """
        self.viewing.hold("GeospatialMatches.offsets")
        var viewed = _in_arena[c_size_t, Self.origin](self.view.offsets, self.queries + 1)
        self.viewing.release()
        return viewed

    def keys(self) raises Error -> Span[Key, Self.origin]:
        """Each match's entry, viewed from the arena this result reads.

        Returns:
            One key per match.
        """
        self.viewing.hold("GeospatialMatches.keys")
        var viewed = _in_arena[Key, Self.origin](self.view.keys, self.written)
        self.viewing.release()
        return viewed

    def distances(self) raises Error -> Span[Distance, Self.origin]:
        """Each match's chord metres, positionally paired with `keys()`.

        Returns:
            One distance per match.
        """
        self.viewing.hold("GeospatialMatches.distances")
        var viewed = _in_arena[Distance, Self.origin](self.view.scores, self.written)
        self.viewing.release()
        return viewed

    def query_keys(self, query: Int) raises Error -> Span[Key, Self.origin]:
        """One query's keys, trimmed to the matches it found. Binding-only.

        Args:
            query: The query's offset in the batch, below `queries`.

        Returns:
            The keys, viewed from the arena this result reads.
        """
        self.viewing.hold("GeospatialMatches.query_keys")
        var begin = self._offset(query)
        var viewed = _in_arena[Key, Self.origin](
            self.view.keys + begin * size_of[Key](), self._offset(query + 1) - begin
        )
        self.viewing.release()
        return viewed

    def query_distances(self, query: Int) raises Error -> Span[Distance, Self.origin]:
        """One query's chord metres, paired positionally with `query_keys`. Binding-only.

        Args:
            query: The query's offset in the batch, below `queries`.

        Returns:
            The distances, viewed from the arena this result reads.
        """
        self.viewing.hold("GeospatialMatches.query_distances")
        var begin = self._offset(query)
        var viewed = _in_arena[Distance, Self.origin](
            self.view.scores + begin * size_of[Distance](), self._offset(query + 1) - begin
        )
        self.viewing.release()
        return viewed

    def key(self, query: Int, rank: Int) raises Error -> Key:
        """One match's key.

        Args:
            query: The query's offset in the batch.
            rank: The match's place among that query's, nearest first.

        Returns:
            The key, copied out of the arena.
        """
        var keys = self.query_keys(query)
        return keys[rank]

    def distance(self, query: Int, rank: Int) raises Error -> Distance:
        """One match's distance, that of `key` at the same `query` and `rank`.

        Args:
            query: The query's offset in the batch.
            rank: The match's place among that query's, nearest first.

        Returns:
            The distance, copied out of the arena.
        """
        var distances = self.query_distances(query)
        return distances[rank]

    def _offset(self, position: Int) -> Int:
        """One offset of the report; a cancelled call left the offsets null."""
        if self.view.offsets == NULL_ADDRESS:
            return 0
        var offsets = Pointer[c_size_t, ImmUntrackedOrigin](unsafe_from_address=self.view.offsets)
        return Int(offsets[unsafe_offset=position])


struct GeospatialRefinePlan[origin: ImmOrigin](Movable):
    """One refine in flight - `usearch_geospatial_refine_plan_t`. Binding-only.

    Passed through `GeospatialRefineConfig.plan`, it opens on the first refine, stays live past a cancel or the
    end of a round, continues on every later refine, and closes with `refine_plan_finish`. That finish,
    or its release by `usearch_geospatial_refine_plan_free`, reopens the index, which admits no insertion and
    no save until then.
    """

    var handle: PlanHandle
    """The opaque handle, and the index and executor every refine naming the plan names."""

    def __init__(
        out self: GeospatialRefinePlan[ImmOrigin(origin_of(index))], ref index: GeospatialIndex, executor: Executor
    ):
        """A plan no refine opened yet, which keeps `index` and `executor` alive as long as it is.

        Args:
            index: The index every refine naming the plan runs on.
            executor: The executor every refine naming the plan runs on.
        """
        self.handle = PlanHandle(
            executor,
            executor.shared[].library.symbols().geospatial_refine_plan_free,
            [index.shared[].address, executor.shared[].address],
            [index.shared],
        )


struct GeospatialReshardPlan[origin: ImmOrigin](Movable):
    """One reshard in flight - `usearch_geospatial_reshard_plan_t`, with its own lists of sources and targets.
    Binding-only.

    Passed through `GeospatialReshardConfig.plan`, it opens on the first reshard, stays live past a cancel,
    moves what is still pending and continues the rounds on every later one, and closes with
    `geospatial_reshard_plan_finish`. That finish, or its release by `usearch_geospatial_reshard_plan_free`,
    reopens every index it names, which admit no insertion and no save until then.
    """

    var handle: PlanHandle
    """The opaque handle, and the indexes and executor every reshard naming the plan names."""

    def __init__[
        sources_origin: ImmOrigin, targets_origin: ImmOrigin, //
    ](
        out self: GeospatialReshardPlan[ImmOrigin(origin_of(_anchor[sources_origin](), _anchor[targets_origin]()))],
        sources: Span[GeospatialIndex, sources_origin],
        targets: Span[GeospatialIndex, targets_origin],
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
            executor.shared[].library.symbols().geospatial_reshard_plan_free,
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


struct GeospatialRefineConfig[
    progress_origin: MutOrigin = MutUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
    plan_origin: MutOrigin = MutUntrackedOrigin,
    phase_origin: MutOrigin = MutUntrackedOrigin,
    index_origin: ImmOrigin = ImmUntrackedOrigin,
](ImplicitlyCopyable):
    """The knobs of `usearch_geospatial_refine_t`; zeroed or absent ones derive what the C interface derives.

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
    var plan: Optional[Pointer[GeospatialRefinePlan[Self.index_origin], Self.plan_origin]]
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
        plan: Optional[Pointer[GeospatialRefinePlan[Self.index_origin], Self.plan_origin]] = Optional[
            Pointer[GeospatialRefinePlan[Self.index_origin], Self.plan_origin]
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


struct GeospatialReshardConfig[
    progress_origin: MutOrigin = MutUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
    plan_origin: MutOrigin = MutUntrackedOrigin,
    phase_origin: MutOrigin = MutUntrackedOrigin,
    indexes_origin: ImmOrigin = ImmUntrackedOrigin,
](ImplicitlyCopyable):
    """The knobs of `usearch_geospatial_reshard_t`; zeroed or absent ones derive what the C interface derives.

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
    var plan: Optional[Pointer[GeospatialReshardPlan[Self.indexes_origin], Self.plan_origin]]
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
        plan: Optional[Pointer[GeospatialReshardPlan[Self.indexes_origin], Self.plan_origin]] = Optional[
            Pointer[GeospatialReshardPlan[Self.indexes_origin], Self.plan_origin]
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


struct GeospatialSearchConfig[
    predicate_origin: ImmOrigin = ImmUntrackedOrigin,
    progress_origin: MutOrigin = MutUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
](ImplicitlyCopyable):
    """The knobs of `usearch_geospatial_search_t`; zeroed or absent ones derive what the C interface
    derives.

    The relation, the time window and the `predicate` narrow the walk's candidates, so a selective one
    wants a wider `expansion_factor`, and a query may hold fewer than `wanted` matches.

    Parameters:
        predicate_origin: The passed predicate's state, inferred where one is passed.
        progress_origin: The passed progress handler's state, inferred where one is passed.
        stats_origin: The passed telemetry slot's origin, inferred where one is passed.
    """

    var relation: GeospatialRelation
    """Which entries count as matches of a query."""
    var metres: Float64
    """The radius in metres; zero ranks by distance alone."""
    var seconds: Float64
    """Slack added to both ends of the query's time interval."""
    var expansion_factor: Int
    """The breadth of the candidates the walk explores; zero derives."""
    var traversal: Traversal
    """A walk, or an exact scan of every entry on RAM and NVMe handles; VRAM answers `UNSUPPORTED`."""
    var predicate: PredicateArguments[Self.predicate_origin]
    """The handler and state judging which candidates are reported; the default admits all."""
    var progress: ProgressArguments[Self.progress_origin]
    """Hears the queries resolved so far; a cancel stops the search with no matches."""
    var stats: Optional[Pointer[DenseTraversalStats, Self.stats_origin]]
    """Receives this call's traversal telemetry, fully overwritten; absent skips reporting."""

    def __init__(
        out self,
        *,
        relation: GeospatialRelation = GeospatialRelation.NEAR,
        metres: Float64 = 0,
        seconds: Float64 = 0,
        expansion_factor: Int = 0,
        traversal: Traversal = Traversal.WALK,
        predicate: PredicateArguments[Self.predicate_origin] = PredicateArguments[Self.predicate_origin](),
        progress: ProgressArguments[Self.progress_origin] = ProgressArguments[Self.progress_origin](),
        stats: Optional[Pointer[DenseTraversalStats, Self.stats_origin]] = Optional[
            Pointer[DenseTraversalStats, Self.stats_origin]
        ](),
    ):
        """Names only the knobs that differ from the derived ones.

        Args:
            relation: Which entries count as matches of a query.
            metres: The radius in metres; zero ranks by distance alone.
            seconds: Slack added to both ends of the query's time interval.
            expansion_factor: The breadth of the candidates the walk explores; zero derives.
            traversal: A walk, or an exact scan of every entry on RAM and NVMe handles.
            predicate: The handler and state judging which candidates are reported; the default admits all.
            progress: Hears the queries resolved so far; a cancel stops the search with no matches.
            stats: Receives this call's traversal telemetry; absent skips reporting.
        """
        self.relation = relation
        self.metres = metres
        self.seconds = seconds
        self.expansion_factor = expansion_factor
        self.traversal = traversal
        self.predicate = predicate
        self.progress = progress
        self.stats = stats


struct GeospatialWithinConfig[
    predicate_origin: ImmOrigin = ImmUntrackedOrigin,
    progress_origin: MutOrigin = MutUntrackedOrigin,
    stats_origin: MutOrigin = MutUntrackedOrigin,
](ImplicitlyCopyable):
    """The knobs of `usearch_geospatial_within_t` beside its radius; zeroed or absent ones derive what
    the C interface derives.

    Containment sizes its own candidates from the cone graph's spanner bound, so it takes no breadth a
    caller could make the report incomplete with.

    Parameters:
        predicate_origin: The passed predicate's state, inferred where one is passed.
        progress_origin: The passed progress handler's state, inferred where one is passed.
        stats_origin: The passed telemetry slot's origin, inferred where one is passed.
    """

    var relation: GeospatialRelation
    """Which entries count as matches of a query."""
    var seconds: Float64
    """Slack added to both ends of the query's time interval."""
    var traversal: Traversal
    """A complete walk, or an exact scan of every entry on RAM and NVMe handles."""
    var predicate: PredicateArguments[Self.predicate_origin]
    """The handler and state judging which entries are reported; the default admits all."""
    var progress: ProgressArguments[Self.progress_origin]
    """Hears the queries resolved so far; a cancel stops the call with no matches."""
    var stats: Optional[Pointer[DenseTraversalStats, Self.stats_origin]]
    """Receives this call's traversal telemetry, fully overwritten; absent skips reporting."""

    def __init__(
        out self,
        *,
        relation: GeospatialRelation = GeospatialRelation.NEAR,
        seconds: Float64 = 0,
        traversal: Traversal = Traversal.WALK,
        predicate: PredicateArguments[Self.predicate_origin] = PredicateArguments[Self.predicate_origin](),
        progress: ProgressArguments[Self.progress_origin] = ProgressArguments[Self.progress_origin](),
        stats: Optional[Pointer[DenseTraversalStats, Self.stats_origin]] = Optional[
            Pointer[DenseTraversalStats, Self.stats_origin]
        ](),
    ):
        """Names only the knobs that differ from the derived ones.

        Args:
            relation: Which entries count as matches of a query.
            seconds: Slack added to both ends of the query's time interval.
            traversal: A complete walk, or an exact scan of every entry on RAM and NVMe handles.
            predicate: The handler and state judging which entries are reported; the default admits all.
            progress: Hears the queries resolved so far; a cancel stops the call with no matches.
            stats: Receives this call's traversal telemetry; absent skips reporting.
        """
        self.relation = relation
        self.seconds = seconds
        self.traversal = traversal
        self.predicate = predicate
        self.progress = progress
        self.stats = stats


# endregion Configs

# region Arguments


@fieldwise_init
struct GeospatialInitRAMArguments(ImplicitlyCopyable):
    """`usearch_geospatial_init_ram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var terrain: GeospatialTerrainArguments
    var connectivity: c_size_t
    var values_per_key: c_size_t
    var ram: RAMOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var shard_capacity: c_size_t
    var memory_limit: c_size_t


@fieldwise_init
struct GeospatialInitVRAMArguments(ImplicitlyCopyable):
    """`usearch_geospatial_init_vram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var terrain: GeospatialTerrainArguments
    var connectivity: c_size_t
    var values_per_key: c_size_t
    var vram: VRAMOptions[ImmUntrackedOrigin]
    var gpu_class_ceiling: GPUClass
    var shard_capacity: c_size_t


@fieldwise_init
struct GeospatialLoadRAMArguments(ImplicitlyCopyable):
    """`usearch_geospatial_load_ram_t`, and `usearch_geospatial_load_ram_buffer_t` with `source` a buffer."""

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
    var terrain: GeospatialTerrainArguments
    var progress: ProgressArguments[MutUntrackedOrigin]


@fieldwise_init
struct GeospatialLoadVRAMArguments(ImplicitlyCopyable):
    """`usearch_geospatial_load_vram_t`, and `usearch_geospatial_load_vram_buffer_t` with `source` a buffer."""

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
    var terrain: GeospatialTerrainArguments
    var progress: ProgressArguments[MutUntrackedOrigin]


@fieldwise_init
struct GeospatialViewRAMArguments(ImplicitlyCopyable):
    """`usearch_geospatial_view_ram_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var path: BytesView[ImmUntrackedOrigin]
    var terrain: GeospatialTerrainArguments
    var cpu_class_ceiling: CPUClass


@fieldwise_init
struct GeospatialViewNVMEArguments(ImplicitlyCopyable):
    """`usearch_geospatial_view_nvme_t`."""

    var index: Pointer[Address, MutUntrackedOrigin]
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var path: BytesView[ImmUntrackedOrigin]
    var nvme: NVMEOptions[ImmUntrackedOrigin]
    var cpu_class_ceiling: CPUClass
    var terrain: GeospatialTerrainArguments
    var key_table_limit: c_size_t


@fieldwise_init
struct GeospatialReserveArguments(ImplicitlyCopyable):
    """`usearch_geospatial_reserve_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var entries: c_size_t


@fieldwise_init
struct GeospatialDescribeArguments(ImplicitlyCopyable):
    """`usearch_geospatial_describe_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var description: Pointer[GeospatialIndexDescription, MutUntrackedOrigin]


@fieldwise_init
struct GeospatialInsertArguments(ImplicitlyCopyable):
    """`usearch_geospatial_insert_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var count: c_size_t
    var keys: KeysView[ImmUntrackedOrigin]
    var observations: Address
    var expansion_factor: c_size_t
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]


@fieldwise_init
struct GeospatialRefineArguments(ImplicitlyCopyable):
    """`usearch_geospatial_refine_t`."""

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
struct GeospatialToleranceArguments(ImplicitlyCopyable, TrivialRegisterPassable):
    """`usearch_geospatial_tolerance_t`."""

    var metres: Float64
    var seconds: Float64


@fieldwise_init
struct GeospatialSearchArguments(ImplicitlyCopyable):
    """`usearch_geospatial_search_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var count: c_size_t
    var queries: Address
    var relation: GeospatialRelation
    var tolerance: GeospatialToleranceArguments
    var matches: Pointer[MatchesViewArguments, MutUntrackedOrigin]
    var arena: Address
    var wanted: c_size_t
    var expansion_factor: c_size_t
    var traversal: Traversal
    var predicate: PredicateArguments[ImmUntrackedOrigin]
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]


@fieldwise_init
struct GeospatialWithinArguments(ImplicitlyCopyable):
    """`usearch_geospatial_within_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var count: c_size_t
    var queries: Address
    var relation: GeospatialRelation
    var tolerance: GeospatialToleranceArguments
    var matches: Pointer[MatchesTapeViewArguments, MutUntrackedOrigin]
    var written: Pointer[c_size_t, MutUntrackedOrigin]
    var arena: Address
    var traversal: Traversal
    var predicate: PredicateArguments[ImmUntrackedOrigin]
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]


@fieldwise_init
struct GeospatialCountArguments(ImplicitlyCopyable):
    """`usearch_geospatial_count_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var key: KeyBytes
    var key_stats: Pointer[GeospatialKeyStats, MutUntrackedOrigin]


@fieldwise_init
struct GeospatialGetArguments(ImplicitlyCopyable):
    """`usearch_geospatial_get_t`."""

    var index: Address
    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var key: KeyBytes
    var observations: Pointer[Address, MutUntrackedOrigin]
    var written: Pointer[c_size_t, MutUntrackedOrigin]
    var arena: Address


@fieldwise_init
struct GeospatialReshardArguments(ImplicitlyCopyable):
    """`usearch_geospatial_reshard_t`."""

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
struct GeospatialMetadataReadArguments(ImplicitlyCopyable):
    """`usearch_geospatial_metadata_read_t`, and `usearch_geospatial_metadata_read_buffer_t` with `source`
    a buffer."""

    var executor: Address
    var outcome: Pointer[Outcome, MutUntrackedOrigin]
    var completion: Completion
    var source: BytesView[ImmUntrackedOrigin]
    var metadata: Pointer[GeospatialMetadata, MutUntrackedOrigin]


comptime GeospatialInitRAM = Verb[GeospatialInitRAMArguments]
comptime GeospatialInitVRAM = Verb[GeospatialInitVRAMArguments]
comptime GeospatialLoadRAM = Verb[GeospatialLoadRAMArguments]
comptime GeospatialLoadVRAM = Verb[GeospatialLoadVRAMArguments]
comptime GeospatialViewRAM = Verb[GeospatialViewRAMArguments]
comptime GeospatialViewNVME = Verb[GeospatialViewNVMEArguments]
comptime GeospatialReserve = Verb[GeospatialReserveArguments]
comptime GeospatialClear = Verb[DenseClearArguments]
comptime GeospatialDescribe = Verb[GeospatialDescribeArguments]
comptime GeospatialInsert = Verb[GeospatialInsertArguments]
comptime GeospatialRefine = Verb[GeospatialRefineArguments]
comptime GeospatialRefinePlanFinish = Verb[DenseRefinePlanFinishArguments]
comptime GeospatialHealth = Verb[DenseHealthArguments]
comptime GeospatialReshard = Verb[GeospatialReshardArguments]
comptime GeospatialReshardPlanFinish = Verb[DenseReshardPlanFinishArguments]
comptime GeospatialSample = Verb[DenseSampleArguments]
comptime GeospatialSearch = Verb[GeospatialSearchArguments]
comptime GeospatialWithin = Verb[GeospatialWithinArguments]
comptime GeospatialCount = Verb[GeospatialCountArguments]
comptime GeospatialGet = Verb[GeospatialGetArguments]
comptime GeospatialCursorInit = Verb[DenseCursorInitArguments]
comptime GeospatialCursorNext = Verb[DenseCursorNextArguments]
comptime GeospatialSave = Verb[DenseSaveArguments]
comptime GeospatialSaveBuffer = Verb[DenseSaveBufferArguments]
comptime GeospatialMetadataRead = Verb[GeospatialMetadataReadArguments]


# endregion Arguments

# region Calls


@fieldwise_init
struct _GeospatialReserveCall(Call):
    """The crossing of `usearch_geospatial_reserve`."""

    comptime Arguments = GeospatialReserveArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_geospatial_reserve"
    var entries: Int

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_reserve

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.entries),
        }

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _GeospatialClearCall(Call):
    """The crossing of `usearch_geospatial_clear`."""

    comptime Arguments = DenseClearArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_geospatial_clear"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_clear

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion}

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _GeospatialDescribeCall(Call):
    """The crossing of `usearch_geospatial_describe`."""

    comptime Arguments = GeospatialDescribeArguments
    comptime Outputs = GeospatialIndexDescription
    comptime Result = GeospatialIndexDescription
    comptime symbol: StaticString = "usearch_geospatial_describe"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_describe

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, outputs}

    def conclude(deinit self, outputs: GeospatialIndexDescription, viewing: ArenaRead) -> GeospatialIndexDescription:
        return outputs


@fieldwise_init
struct _GeospatialCountCall(Call):
    """The crossing of `usearch_geospatial_count`."""

    comptime Arguments = GeospatialCountArguments
    comptime Outputs = GeospatialKeyStats
    comptime Result = GeospatialKeyStats
    comptime symbol: StaticString = "usearch_geospatial_count"
    var key: Key

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_count

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, KeyBytes.of(self.key), outputs}

    def conclude(deinit self, outputs: GeospatialKeyStats, viewing: ArenaRead) -> GeospatialKeyStats:
        return outputs


@fieldwise_init
struct GeospatialGetOutputs(Defaultable, ImplicitlyCopyable):
    """What `usearch_geospatial_get` writes through its pointers."""

    var observations: Address
    var written: c_size_t

    def __init__(out self):
        """Nothing exported."""
        self.observations = NULL_ADDRESS
        self.written = c_size_t(0)


@fieldwise_init
struct _GeospatialGetCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_geospatial_get`, which uses the arena its observations land in."""

    comptime Arguments = GeospatialGetArguments
    comptime Outputs = GeospatialGetOutputs
    comptime Result = GeospatialObservations[Self.origin]
    comptime symbol: StaticString = "usearch_geospatial_get"
    var key: Key
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_get

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            KeyBytes.of(self.key),
            Pointer(to=outputs[].observations),
            Pointer(to=outputs[].written),
            self.arena.address,
        }

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: GeospatialGetOutputs, viewing: ArenaRead) -> Self.Result:
        return {outputs.observations, Int(outputs.written), viewing}


@fieldwise_init
struct _GeospatialInsertCall(Call):
    """The crossing of `usearch_geospatial_insert`."""

    comptime Arguments = GeospatialInsertArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_geospatial_insert"
    var keys: KeysView[ImmUntrackedOrigin]
    var keys_count: Int
    var observations: Address
    var count: Int
    var expansion_factor: Int
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_insert

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.count),
            self.keys,
            self.observations,
            c_size_t(self.expansion_factor),
            self.progress,
            self.stats,
        }

    def lengths_agree(self) -> Bool:
        return self.keys_count == self.count

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _GeospatialRefineCall(Call):
    """The crossing of `usearch_geospatial_refine`."""

    comptime Arguments = GeospatialRefineArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_geospatial_refine"
    var refine: RefineOptionsArguments
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]
    var plan: Optional[Pointer[PlanHandle, MutUntrackedOrigin]]
    var phase: Optional[Pointer[PhaseProgress, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_refine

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
struct _GeospatialRefinePlanFinishCall(Call):
    """The crossing of `usearch_geospatial_refine_plan_finish`."""

    comptime Arguments = DenseRefinePlanFinishArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_geospatial_refine_plan_finish"
    var plan: Address

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_refine_plan_finish

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, self.plan, outputs}

    def conclude(deinit self, outputs: DenseRefineReport, viewing: ArenaRead) -> DenseRefineReport:
        return outputs


@fieldwise_init
struct _GeospatialHealthCall(Call):
    """The crossing of `usearch_geospatial_health`."""

    comptime Arguments = DenseHealthArguments
    comptime Outputs = DenseReachability
    comptime Result = DenseReachability
    comptime symbol: StaticString = "usearch_geospatial_health"

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_health

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, outputs}

    def conclude(deinit self, outputs: DenseReachability, viewing: ArenaRead) -> DenseReachability:
        return outputs


struct _GeospatialReshardCall(Call):
    """The crossing of `usearch_geospatial_reshard`, which keeps the handle lists on the heap until the
    call is final."""

    comptime Arguments = GeospatialReshardArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_geospatial_reshard"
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
        sources: Span[GeospatialIndex, sources_origin],
        targets: Span[GeospatialIndex, targets_origin],
        config: GeospatialReshardConfig[...],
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
        return library.symbols().geospatial_reshard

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
struct _GeospatialReshardPlanFinishCall(Call):
    """The crossing of `usearch_geospatial_reshard_plan_finish`."""

    comptime Arguments = DenseReshardPlanFinishArguments
    comptime Outputs = DenseRefineReport
    comptime Result = DenseRefineReport
    comptime symbol: StaticString = "usearch_geospatial_reshard_plan_finish"
    var plan: Address

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_reshard_plan_finish

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.executor, head.outcome, head.completion, self.plan, outputs}

    def conclude(deinit self, outputs: DenseRefineReport, viewing: ArenaRead) -> DenseRefineReport:
        return outputs


@fieldwise_init
struct _GeospatialSampleCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_geospatial_sample`, which uses the arena its draws are written in."""

    comptime Arguments = DenseSampleArguments
    comptime Outputs = DenseSampleOutputs
    comptime Result = DenseDraws[Self.origin]
    comptime symbol: StaticString = "usearch_geospatial_sample"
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
        return library.symbols().geospatial_sample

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
struct _GeospatialSearchCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_geospatial_search`, which uses the arena its matches land in."""

    comptime Arguments = GeospatialSearchArguments
    comptime Outputs = MatchesViewArguments
    comptime Result = Matches[Self.origin]
    comptime symbol: StaticString = "usearch_geospatial_search"
    var queries: Address
    var count: Int
    var relation: GeospatialRelation
    var tolerance: GeospatialToleranceArguments
    var wanted: Int
    var arena: ArenaHandle
    var expansion_factor: Int
    var traversal: Traversal
    var predicate: PredicateArguments[ImmUntrackedOrigin]
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_search

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.count),
            self.queries,
            self.relation,
            self.tolerance,
            outputs,
            self.arena.address,
            c_size_t(self.wanted),
            c_size_t(self.expansion_factor),
            self.traversal,
            self.predicate,
            self.progress,
            self.stats,
        }

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: MatchesViewArguments, viewing: ArenaRead) -> Self.Result:
        return {outputs, self.count, viewing}


@fieldwise_init
struct GeospatialWithinOutputs(Defaultable, ImplicitlyCopyable):
    """What `usearch_geospatial_within` writes through its pointers."""

    var matches: MatchesTapeViewArguments
    var written: c_size_t

    def __init__(out self):
        """No matches."""
        self.matches = MatchesTapeViewArguments()
        self.written = c_size_t(0)


@fieldwise_init
struct _GeospatialWithinCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_geospatial_within`, which uses the arena its report lands in."""

    comptime Arguments = GeospatialWithinArguments
    comptime Outputs = GeospatialWithinOutputs
    comptime Result = GeospatialMatches[Self.origin]
    comptime symbol: StaticString = "usearch_geospatial_within"
    var queries: Address
    var count: Int
    var relation: GeospatialRelation
    var tolerance: GeospatialToleranceArguments
    var arena: ArenaHandle
    var traversal: Traversal
    var predicate: PredicateArguments[ImmUntrackedOrigin]
    var progress: ProgressArguments[MutUntrackedOrigin]
    var stats: Optional[Pointer[DenseTraversalStats, MutUntrackedOrigin]]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_within

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            head.index,
            head.executor,
            head.outcome,
            head.completion,
            c_size_t(self.count),
            self.queries,
            self.relation,
            self.tolerance,
            Pointer(to=outputs[].matches),
            Pointer(to=outputs[].written),
            self.arena.address,
            self.traversal,
            self.predicate,
            self.progress,
            self.stats,
        }

    def arena_handle(self) -> ArenaHandle:
        return self.arena

    def conclude(deinit self, outputs: GeospatialWithinOutputs, viewing: ArenaRead) -> Self.Result:
        return {outputs.matches, self.count, Int(outputs.written), viewing}


@fieldwise_init
struct _GeospatialSaveCall(Call):
    """The crossing of `usearch_geospatial_save`."""

    comptime Arguments = DenseSaveArguments
    comptime Outputs = Unwritten
    comptime Result = NoneType
    comptime symbol: StaticString = "usearch_geospatial_save"
    var path: BytesView[ImmUntrackedOrigin]

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_save

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {head.index, head.executor, head.outcome, head.completion, self.path, ProgressArguments()}

    def conclude(deinit self, outputs: Unwritten, viewing: ArenaRead) -> NoneType:
        return None


@fieldwise_init
struct _GeospatialSaveBufferCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_geospatial_save_buffer`, which uses the arena the monolith lands in."""

    comptime Arguments = DenseSaveBufferArguments
    comptime Outputs = DenseSaveBufferOutputs
    comptime Result = Monolith[Self.origin]
    comptime symbol: StaticString = "usearch_geospatial_save_buffer"
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_save_buffer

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
struct _GeospatialCursorNextCall[origin: ImmOrigin](Call):
    """The crossing of `usearch_geospatial_cursor_next`, which uses the arena its batch lands in."""

    comptime Arguments = DenseCursorNextArguments
    comptime Outputs = DenseCursorNextOutputs
    comptime Result = DenseBatch[Self.origin]
    comptime symbol: StaticString = "usearch_geospatial_cursor_next"
    var cursor: Address
    var links: Bool
    var wanted: Int
    var arena: ArenaHandle

    @staticmethod
    def verb(library: Library) -> Verb[Self.Arguments]:
        return library.symbols().geospatial_cursor_next

    def arguments(self, head: CallHead, outputs: Pointer[Self.Outputs, MutUntrackedOrigin]) -> Self.Arguments:
        return {
            self.cursor,
            head.outcome,
            head.index,
            head.executor,
            head.completion,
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


struct GeospatialIndex(GeospatialVerbs, Movable):
    """A geospatial index, released when it goes out of scope.

    Insertions and searches overlap freely on a host handle, as on a dense one. Verbs called on the
    index run on the calling thread; `index.on(executor)` runs the same verbs blocking on an
    executor, and `index.deferred(executor)` submits them there.
    """

    var shared: ArcPointer[_Opened]
    """The `usearch_geospatial_index_t` and its engine, refcounted so the last holder frees the index."""

    # region Lifetime

    def __init__(out self, *, library: Library, address: Address):
        """Adopts a handle the engine just created.

        Args:
            library: The loaded engine the handle was created through, and is freed through.
            address: A `usearch_geospatial_index_t` whose lifetime this index takes over.
        """
        self.shared = ArcPointer(_Opened(library, address, library.symbols().geospatial_free))

    @staticmethod
    def init_ram[
        terrain_origin: ImmOrigin, ram_origin: ImmOrigin, //
    ](
        library: Library,
        options: GeospatialOptions[terrain_origin] = GeospatialOptions(),
        ram: RAMOptions[ram_origin] = RAMOptions(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Initializes an empty, mutable index in host memory. Calls `usearch_geospatial_init_ram`.

        Parameters:
            terrain_origin: The options' viewed terrain, inferred from the argument.
            ram_origin: The placement's viewed domain array, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            options: The terrain and the graph's bounds; the terrain stays allocated, owned by the caller, for the handle's lifetime.
            ram: The memory domains to place one shard on apiece.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index.

        Raises:
            `Error` with `INVALID_ARGUMENT` for a terrain both viewed and filled, or
            `CONFIG_MISMATCH` for one whose steps are not positive.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            GeospatialInitRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                options.terrain.arguments,
                options.connectivity,
                options.values_per_key,
                ram.arguments(),
                cpu_class_ceiling,
                c_size_t(shard_capacity),
                c_size_t(0),
            ),
            library.symbols().geospatial_init_ram,
        )
        library._check(written_in(outcome), "usearch_geospatial_init_ram")
        return Self(library=library, address=written_in(created))

    @staticmethod
    def init_vram[
        terrain_origin: ImmOrigin, vram_origin: ImmOrigin, //
    ](
        library: Library,
        options: GeospatialOptions[terrain_origin],
        vram: VRAMOptions[vram_origin],
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Initializes an empty, mutable index in device memory. Calls `usearch_geospatial_init_vram`.

        Parameters:
            terrain_origin: The options' viewed terrain, inferred from the argument.
            vram_origin: The placement's viewed device array, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            options: The terrain and the graph's bounds; the terrain stays allocated, owned by the caller, for the handle's lifetime.
            vram: The device to place the index on.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index.

        Raises:
            `Error` with `UNSUPPORTED` for a filled terrain or a `values_per_key` bound, or if no
            device can be selected or claimed.
        """
        var created = stack_allocation[1, Address]()
        created[unsafe_offset=0] = NULL_ADDRESS
        var outcome = stack_allocation[1, Outcome]()
        outcome[unsafe_offset=0] = Outcome()
        _cross(
            GeospatialInitVRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                options.terrain.arguments,
                options.connectivity,
                options.values_per_key,
                vram.arguments(),
                gpu_class_ceiling,
                c_size_t(shard_capacity),
            ),
            library.symbols().geospatial_init_vram,
        )
        library._check(written_in(outcome), "usearch_geospatial_init_vram")
        return Self(library=library, address=written_in(created))

    @staticmethod
    def load_ram[
        path_origin: ImmOrigin, ram_origin: ImmOrigin, terrain_origin: ImmOrigin, //
    ](
        executor: Executor,
        path: StringSpan[path_origin],
        ram: RAMOptions[ram_origin] = RAMOptions(),
        values_per_key: Int = 0,
        connectivity: Int = 0,
        terrain: GeospatialTerrain[terrain_origin] = GeospatialTerrain(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a checkpoint into a new, mutable index in host memory. Calls `usearch_geospatial_load_ram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            ram_origin: The placement's viewed domain array, inferred from the argument.
            terrain_origin: The viewed terrain, inferred from the argument.

        Args:
            executor: The executor the read fans out over; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            ram: The memory domains to place the parts on.
            values_per_key: Upper bound on observations sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            terrain: The elevation sight lines clear, which no checkpoint holds.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the checkpoint cannot be read or decoded.
        """
        return Self._load_ram(
            executor,
            executor.shared[].library.symbols().geospatial_load_ram,
            BytesView.of(path).arguments(),
            ram.arguments(),
            values_per_key,
            connectivity,
            terrain.arguments,
            cpu_class_ceiling,
            shard_capacity,
            "usearch_geospatial_load_ram",
        )

    @staticmethod
    def load_ram_buffer[
        buffer_origin: ImmOrigin, ram_origin: ImmOrigin, terrain_origin: ImmOrigin, //
    ](
        executor: Executor,
        buffer: Span[UInt8, buffer_origin],
        ram: RAMOptions[ram_origin] = RAMOptions(),
        values_per_key: Int = 0,
        connectivity: Int = 0,
        terrain: GeospatialTerrain[terrain_origin] = GeospatialTerrain(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a monolith from a memory buffer into a new, mutable index in host memory.
        Calls `usearch_geospatial_load_ram_buffer`.

        Parameters:
            buffer_origin: The source bytes' origin, inferred from the argument.
            ram_origin: The placement's viewed domain array, inferred from the argument.
            terrain_origin: The viewed terrain, inferred from the argument.

        Args:
            executor: The executor the copy fans out over; it also supplies its queues.
            buffer: Source holding one serialized monolith.
            ram: The memory domains to place shards on; the monolith lands whole on the first.
            values_per_key: Upper bound on observations sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            terrain: The elevation sight lines clear, which no checkpoint holds.
            cpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the bytes cannot be decoded.
        """
        return Self._load_ram(
            executor,
            executor.shared[].library.symbols().geospatial_load_ram_buffer,
            BytesView.of(buffer).arguments(),
            ram.arguments(),
            values_per_key,
            connectivity,
            terrain.arguments,
            cpu_class_ceiling,
            shard_capacity,
            "usearch_geospatial_load_ram_buffer",
        )

    @staticmethod
    def _load_ram(
        executor: Executor,
        verb: GeospatialLoadRAM,
        source: BytesView[ImmUntrackedOrigin],
        ram: RAMOptions[ImmUntrackedOrigin],
        values_per_key: Int,
        connectivity: Int,
        terrain: GeospatialTerrainArguments,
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
            GeospatialLoadRAMArguments(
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
                terrain,
                ProgressArguments(),
            ),
            verb,
        )
        executor.shared[].library._check(written_in(outcome), detail)
        return Self(library=executor.shared[].library, address=written_in(created))

    @staticmethod
    def load_vram[
        path_origin: ImmOrigin, vram_origin: ImmOrigin, terrain_origin: ImmOrigin, //
    ](
        executor: Executor,
        path: StringSpan[path_origin],
        vram: VRAMOptions[vram_origin],
        values_per_key: Int = 0,
        connectivity: Int = 0,
        terrain: GeospatialTerrain[terrain_origin] = GeospatialTerrain(),
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a checkpoint into a new, mutable index in device memory. Calls `usearch_geospatial_load_vram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            vram_origin: The placement's viewed device array, inferred from the argument.
            terrain_origin: The viewed terrain, inferred from the argument.

        Args:
            executor: The executor the upload runs on; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            vram: The device to place the index on.
            values_per_key: Upper bound on observations sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            terrain: The elevation sight lines clear, which no checkpoint holds.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the checkpoint cannot be read, or a device cannot hold it.
        """
        return Self._load_vram(
            executor,
            executor.shared[].library.symbols().geospatial_load_vram,
            BytesView.of(path).arguments(),
            vram.arguments(),
            values_per_key,
            connectivity,
            terrain.arguments,
            gpu_class_ceiling,
            shard_capacity,
            "usearch_geospatial_load_vram",
        )

    @staticmethod
    def load_vram_buffer[
        buffer_origin: ImmOrigin, vram_origin: ImmOrigin, terrain_origin: ImmOrigin, //
    ](
        executor: Executor,
        buffer: Span[UInt8, buffer_origin],
        vram: VRAMOptions[vram_origin],
        values_per_key: Int = 0,
        connectivity: Int = 0,
        terrain: GeospatialTerrain[terrain_origin] = GeospatialTerrain(),
        gpu_class_ceiling: GPUClass = GPUClass.UNKNOWN,
        shard_capacity: Int = 0,
    ) raises Error -> Self:
        """Copies a monolith from a memory buffer into a new, mutable index in device memory.
        Calls `usearch_geospatial_load_vram_buffer`.

        Parameters:
            buffer_origin: The source bytes' origin, inferred from the argument.
            vram_origin: The placement's viewed device array, inferred from the argument.
            terrain_origin: The viewed terrain, inferred from the argument.

        Args:
            executor: The executor the upload runs on; it also supplies its queues.
            buffer: Source holding one serialized monolith.
            vram: The device to place the index on.
            values_per_key: Upper bound on observations sharing one key, which no checkpoint records.
            connectivity: Neighbor IDs per node, at least the checkpoint's; zero keeps the checkpoint's.
            terrain: The elevation sight lines clear, which no checkpoint holds.
            gpu_class_ceiling: The newest class dispatch may pick; `UNKNOWN` means no ceiling.
            shard_capacity: Entries one shard holds before the index opens another; zero derives.

        Returns:
            The new index; a failed load creates none.

        Raises:
            `Error` if the bytes cannot be decoded, or a device cannot hold them.
        """
        return Self._load_vram(
            executor,
            executor.shared[].library.symbols().geospatial_load_vram_buffer,
            BytesView.of(buffer).arguments(),
            vram.arguments(),
            values_per_key,
            connectivity,
            terrain.arguments,
            gpu_class_ceiling,
            shard_capacity,
            "usearch_geospatial_load_vram_buffer",
        )

    @staticmethod
    def _load_vram(
        executor: Executor,
        verb: GeospatialLoadVRAM,
        source: BytesView[ImmUntrackedOrigin],
        vram: VRAMOptions[ImmUntrackedOrigin],
        values_per_key: Int,
        connectivity: Int,
        terrain: GeospatialTerrainArguments,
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
            GeospatialLoadVRAMArguments(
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
                terrain,
                ProgressArguments(),
            ),
            verb,
        )
        executor.shared[].library._check(written_in(outcome), detail)
        return Self(library=executor.shared[].library, address=written_in(created))

    @staticmethod
    def view_ram[
        path_origin: ImmOrigin, terrain_origin: ImmOrigin, //
    ](
        library: Library,
        path: StringSpan[path_origin],
        terrain: GeospatialTerrain[terrain_origin] = GeospatialTerrain(),
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
    ) raises Error -> Self:
        """Serves a checkpoint in place through a memory mapping, as a read-only index.
        Calls `usearch_geospatial_view_ram`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            terrain_origin: The viewed terrain, inferred from the argument.

        Args:
            library: The loaded engine, kept so the shared object stays mapped.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            terrain: The elevation sight lines clear, which no checkpoint holds.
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
            GeospatialViewRAMArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                BytesView.of(path).arguments(),
                terrain.arguments,
                cpu_class_ceiling,
            ),
            library.symbols().geospatial_view_ram,
        )
        library._check(written_in(outcome), "usearch_geospatial_view_ram")
        return Self(library=library, address=written_in(created))

    @staticmethod
    def view_nvme[
        path_origin: ImmOrigin, nvme_origin: ImmOrigin, terrain_origin: ImmOrigin, //
    ](
        executor: Executor,
        path: StringSpan[path_origin],
        nvme: NVMEOptions[nvme_origin] = NVMEOptions(),
        terrain: GeospatialTerrain[terrain_origin] = GeospatialTerrain(),
        key_table_limit: Int = 0,
        cpu_class_ceiling: CPUClass = CPUClass.UNKNOWN,
    ) raises Error -> Self:
        """Serves a checkpoint in place from NVMe drives, read through the executor's rings.
        Calls `usearch_geospatial_view_nvme`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.
            nvme_origin: The options' viewed path array, inferred from the argument.
            terrain_origin: The viewed terrain, inferred from the argument.

        Args:
            executor: The NVMe executor whose rings read the checkpoint; it also supplies its queues.
            path: The manifest of a sharded checkpoint, or a single `.safegraphs` monolith.
            nvme: The devices the parts are served from; naming none serves each where it points.
            terrain: The elevation sight lines clear, which no checkpoint holds.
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
            GeospatialViewNVMEArguments(
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                executor.shared[].address,
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                Completion.BLOCKING,
                BytesView.of(path).arguments(),
                nvme.arguments(),
                cpu_class_ceiling,
                terrain.arguments,
                c_size_t(key_table_limit),
            ),
            executor.shared[].library.symbols().geospatial_view_nvme,
        )
        executor.shared[].library._check(written_in(outcome), "usearch_geospatial_view_nvme")
        return Self(library=executor.shared[].library, address=written_in(created))

    # endregion Lifetime

    # region Receivers

    def on(ref self, ref executor: Executor) -> GeospatialIndexOn[ImmOrigin(origin_of(self, executor))]:
        """The same verbs, blocking on `executor`, refused while another call holds it. Binding-only.

        Args:
            executor: The executor every verb runs on; its kind must match the handle's residency.

        Returns:
            A receiver viewing both, which neither may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return GeospatialIndexOn[combined](
            Pointer[GeospatialIndex, combined](to=self),
            executor.shared,
        )

    def deferred(ref self, ref executor: Executor) -> GeospatialIndexDeferredOn[ImmOrigin(origin_of(self, executor))]:
        """The same verbs, each submitted to `executor` and answering a `Deferred` at once. Binding-only.

        Args:
            executor: The executor every verb is submitted to; its kind must match the handle's residency.

        Returns:
            A receiver viewing both, which neither it nor any `Deferred` it answers may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return GeospatialIndexDeferredOn[combined](
            Pointer[GeospatialIndex, combined](to=self),
            executor.shared,
        )

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` on the calling thread."""
        return _block(self.shared[].library, call^, self.shared[].address, NULL_ADDRESS)

    def cursor(ref self) raises Error -> GeospatialCursor[ImmOrigin(origin_of(self))]:
        """Opens a walk over every entry as stored, its pulls on the calling thread.
        Calls `usearch_geospatial_cursor_init`.

        Returns:
            The cursor, which uses the index and cannot outlive it.

        Raises:
            `Error` if the index is closed or the cursor finds no memory.
        """
        return GeospatialCursor[ImmOrigin(origin_of(self))](self.shared, 0, None)

    def cursor[
        starts_origin: ImmOrigin, //
    ](ref self, starts: Span[Key, starts_origin]) raises Error -> GeospatialCursor[ImmOrigin(origin_of(self))]:
        """Opens a walk from `starts`, its pulls on the calling thread. Calls `usearch_geospatial_cursor_init`.

        Parameters:
            starts_origin: The start keys' origin, inferred from the argument.

        Args:
            starts: The keys to walk from, the walk yielding their entries first.

        Returns:
            The cursor, which uses the index and cannot outlive it.

        Raises:
            `Error` if the index is closed or the cursor finds no memory.
        """
        return GeospatialCursor[ImmOrigin(origin_of(self))](
            self.shared,
            len(starts),
            starts.unsafe_ptr().unsafe_origin_cast[ImmUntrackedOrigin](),
        )

    # endregion Receivers


trait GeospatialVerbs:
    """The verbs every blocking receiver offers - the index on the calling thread, and
    `index.on(executor)` on an executor - each written once over the receiver's `_route`."""

    def _route[C: Call](self, var call: C) raises Error -> C.Result:
        """Runs `call` to its final status on this receiver's executor and answers its result."""
        ...

    def reserve(self, entries: Int) raises Error:
        """Reserves room for incoming entries ahead of insertion. Calls `usearch_geospatial_reserve`.

        Args:
            entries: The desired total capacity in entries, including the current size.

        Raises:
            `Error` if the reservation cannot be satisfied.
        """
        _ = self._route(_GeospatialReserveCall(entries))

    def clear(self) raises Error:
        """Erases every entry, keeping the reserved capacity and the terrain. Calls `usearch_geospatial_clear`.

        Raises:
            `Error` with `READ_ONLY` if the handle serves its checkpoint in place.
        """
        _ = self._route(_GeospatialClearCall())

    def describe(self) raises Error -> GeospatialIndexDescription:
        """Reports the frozen metadata and the current counters in one call. Calls `usearch_geospatial_describe`.

        Returns:
            The description.

        Raises:
            `Error` if the engine refuses the query.
        """
        return self._route(_GeospatialDescribeCall())

    def insert[
        keys_origin: ImmOrigin, observations_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        keys: Span[Key, keys_origin],
        observations: Span[GeospatialObservation, observations_origin],
        config: DenseInsertConfig[progress_origin, stats_origin] = DenseInsertConfig(),
    ) raises Error:
        """Adds observations under their keys, all or nothing. Calls `usearch_geospatial_insert`.

        Parameters:
            keys_origin: The key run's origin, inferred from the argument.
            observations_origin: The observations' origin, inferred with it.
            progress_origin: The passed progress handler's state, inferred with it.
            stats_origin: The passed telemetry slot's origin, inferred with it.

        Args:
            keys: One key per observation; keys need not be unique, so frames of one clip share it.
            observations: The observations to insert, each with a latitude and a longitude.
            config: The breadth of the candidates and the telemetry slot.

        Raises:
            `Error` with `SHAPE_MISMATCH` when the keys and observations differ in count,
            `INVALID_ARGUMENT` for one without a position, `OVERFLOW` past `values_per_key`, or
            `READ_ONLY` for a view.
        """
        _ = self._route(_insert_call(keys, observations, config))

    def refine[
        progress_origin: MutOrigin,
        stats_origin: MutOrigin,
        plan_origin: MutOrigin,
        phase_origin: MutOrigin,
        index_origin: ImmOrigin,
        //,
    ](
        self,
        config: GeospatialRefineConfig[
            progress_origin, stats_origin, plan_origin, phase_origin, index_origin
        ] = GeospatialRefineConfig(),
    ) raises Error -> DenseRefineReport:
        """Runs one round over the whole graph, healing islands and re-stitching neighborhoods, or
        continues `config.plan`. Calls `usearch_geospatial_refine`.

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

    def refine_plan_finish(self, plan: GeospatialRefinePlan[_]) raises Error -> DenseRefineReport:
        """Closes a refine plan and reopens the index; a refused call leaves the plan live for another try.
        Calls `usearch_geospatial_refine_plan_finish`.

        Args:
            plan: The plan a refine on this index and executor opened.

        Returns:
            What the whole plan did to the graph.

        Raises:
            `Error` with `INVALID_ARGUMENT` for a finished plan, and `UNINITIALIZED` for one no refine
            opened.
        """
        return self._route(_GeospatialRefinePlanFinishCall(plan.handle.address))

    def health(self) raises Error -> DenseReachability:
        """Measures how much of the graph a search reaches from the root. Calls `usearch_geospatial_health`.

        Returns:
            The audit; entries it misses stay unfound until a `refine` re-links them.

        Raises:
            `Error` if the engine refuses the audit.
        """
        return self._route(_GeospatialHealthCall())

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
        a shown or earlier draw and placed in three dimensions. Calls `usearch_geospatial_sample`.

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
        queries: Span[GeospatialObservation, queries_origin],
        wanted: Int,
        mut arena: Arena,
        config: GeospatialSearchConfig[predicate_origin, progress_origin, stats_origin] = GeospatialSearchConfig(),
    ) raises Error -> Matches[ImmOrigin(origin_of(arena))]:
        """Finds the `wanted` nearest entries of every query observation that the relation admits,
        writing the matches in a passed arena. Calls `usearch_geospatial_search`.

        Parameters:
            queries_origin: The query observations' origin, inferred from the argument.
            predicate_origin: The passed predicate's state, inferred with it.
            progress_origin: The passed progress handler's state, inferred with it.
            stats_origin: The passed telemetry slot's origin, inferred with it.

        Args:
            queries: The query observations.
            wanted: Matches per query - the "k"; zero lands only the counts.
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.
            config: The relation, the radius and time slack, the breadth, the predicate and the telemetry slot.

        Returns:
            Every query's matches in chord metres, nearest first, read in place from the arena.

        Raises:
            `Error` with `UNSUPPORTED` for `VISIBLE` on a handle without terrain, or a predicate passed
            to a VRAM handle.
        """
        return self._route(_search_call[ImmOrigin(origin_of(arena))](queries, wanted, arena._handle, config))

    def within[
        queries_origin: ImmOrigin, predicate_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        queries: Span[GeospatialObservation, queries_origin],
        metres: Float64,
        mut arena: Arena,
        config: GeospatialWithinConfig[predicate_origin, progress_origin, stats_origin] = GeospatialWithinConfig(),
    ) raises Error -> GeospatialMatches[ImmOrigin(origin_of(arena))]:
        """Reports every entry within `metres` of each query observation that the relation admits,
        however many, writing them in a passed arena. Calls `usearch_geospatial_within`.

        Parameters:
            queries_origin: The query observations' origin, inferred from the argument.
            predicate_origin: The passed predicate's state, inferred with it.
            progress_origin: The passed progress handler's state, inferred with it.
            stats_origin: The passed telemetry slot's origin, inferred with it.

        Args:
            queries: The query observations.
            metres: The radius, positive.
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.
            config: The relation, the time slack, the traversal, the predicate and the telemetry slot.

        Returns:
            Every query's matches in chord metres, read in place from the arena.

        Raises:
            `Error` with `INVALID_ARGUMENT` for a zero radius, or `UNSUPPORTED` for `VISIBLE` on a
            handle without terrain.
        """
        return self._route(_within_call[ImmOrigin(origin_of(arena))](queries, metres, arena._handle, config))

    def count(self, key: Key) raises Error -> GeospatialKeyStats:
        """How many observations one key holds. Calls `usearch_geospatial_count`.

        Args:
            key: The key whose entries are counted.

        Returns:
            The observations under the key.

        Raises:
            `Error` if the engine refuses the query.
        """
        return self._route(_GeospatialCountCall(key))

    def get(self, key: Key, mut arena: Arena) raises Error -> GeospatialObservations[ImmOrigin(origin_of(arena))]:
        """Exports every observation stored under one key into a passed arena, in insertion order and
        within the rounding the index stores them at. Calls `usearch_geospatial_get`.

        Args:
            key: The key whose entries are exported.
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.

        Returns:
            The observations, read in place from the arena; none when the key is absent.

        Raises:
            `Error` if the arena belongs to another residency, device or call.
        """
        return self._route(_GeospatialGetCall[ImmOrigin(origin_of(arena))](key, arena._handle))

    def save[path_origin: ImmOrigin, //](self, path: StringSpan[path_origin]) raises Error:
        """Writes a checkpoint, the path extension picking the layout. Calls `usearch_geospatial_save`.

        Parameters:
            path_origin: The path bytes' origin, inferred from the argument.

        Args:
            path: Destination path, whose extension picks the layout.

        Raises:
            `Error` if the destination cannot be written, or `UNSUPPORTED` for an NVMe view.
        """
        _ = self._route(_GeospatialSaveCall(BytesView.of(path).arguments()))

    def save_buffer(self, mut arena: Arena) raises Error -> Monolith[ImmOrigin(origin_of(arena))]:
        """Serializes the index as one monolith into a passed arena. Calls `usearch_geospatial_save_buffer`.

        Args:
            arena: The arena to rewind and refill, which the result views; a failed call leaves it valid.

        Returns:
            The monolith, read in place from the arena.

        Raises:
            `Error` if the engine refuses the write.
        """
        return self._route(_GeospatialSaveBufferCall[ImmOrigin(origin_of(arena))](arena._handle))


struct GeospatialIndexOn[origin: ImmOrigin](GeospatialVerbs, ImplicitlyCopyable):
    """An index bound to the executor its verbs block on, as `index.on(executor)` answers it. Binding-only.

    Parameters:
        origin: The index and the executor, which this receiver views.
    """

    var index: Pointer[GeospatialIndex, Self.origin]
    """The index every verb addresses."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every verb runs on, freed only after the receiver."""

    def __init__(out self, index: Pointer[GeospatialIndex, Self.origin], executor: ArcPointer[_Spawned]):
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


def _refine_call(config: GeospatialRefineConfig[...]) -> _GeospatialRefineCall:
    """Lowers a refinement's passed slots into its crossing."""
    return _GeospatialRefineCall(
        RefineOptionsArguments(c_size_t(config.expansion_factor), c_size_t(config.memory_limit)),
        config.progress.arguments(),
        _slot(config.stats),
        _slot(Optional(Pointer(to=config.plan.value()[].handle))) if config.plan else None,
        _slot(config.phase),
    )


def _insert_call[
    keys_origin: ImmOrigin, observations_origin: ImmOrigin
](
    keys: Span[Key, keys_origin],
    observations: Span[GeospatialObservation, observations_origin],
    config: DenseInsertConfig[...],
) -> _GeospatialInsertCall:
    """Lowers an insertion's viewed inputs into its crossing."""
    return _GeospatialInsertCall(
        KeysView.of(keys).arguments(),
        len(keys),
        Int(observations.unsafe_ptr()),
        len(observations),
        config.expansion_factor,
        config.progress.arguments(),
        _slot(config.stats),
    )


def _sample_call[
    origin: ImmOrigin
](wanted: Int, arena: ArenaHandle, config: DenseSampleConfig[...]) -> _GeospatialSampleCall[origin]:
    """Lowers a sample's viewed inputs into its crossing."""
    return _GeospatialSampleCall[origin](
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
    queries: Span[GeospatialObservation, queries_origin],
    wanted: Int,
    arena: ArenaHandle,
    config: GeospatialSearchConfig[...],
) -> _GeospatialSearchCall[origin]:
    """Lowers a search's viewed inputs into its crossing."""
    return _GeospatialSearchCall[origin](
        Int(queries.unsafe_ptr()),
        len(queries),
        config.relation,
        GeospatialToleranceArguments(config.metres, config.seconds),
        wanted,
        arena,
        config.expansion_factor,
        config.traversal,
        config.predicate.arguments(),
        config.progress.arguments(),
        _slot(config.stats),
    )


def _within_call[
    origin: ImmOrigin, queries_origin: ImmOrigin
](
    queries: Span[GeospatialObservation, queries_origin],
    metres: Float64,
    arena: ArenaHandle,
    config: GeospatialWithinConfig[...],
) -> _GeospatialWithinCall[origin]:
    """Lowers a containment query's viewed inputs into its crossing."""
    return _GeospatialWithinCall[origin](
        Int(queries.unsafe_ptr()),
        len(queries),
        config.relation,
        GeospatialToleranceArguments(metres, config.seconds),
        arena,
        config.traversal,
        config.predicate.arguments(),
        config.progress.arguments(),
        _slot(config.stats),
    )


struct GeospatialIndexDeferredOn[origin: ImmOrigin](ImplicitlyCopyable):
    """An index bound to the executor its verbs are submitted to, as `index.deferred(executor)` answers
    it: every verb answers a `Deferred` at once. Binding-only.

    Parameters:
        origin: The index and the executor, which this receiver views.
    """

    var index: Pointer[GeospatialIndex, Self.origin]
    """The index every verb addresses."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every verb is submitted to, freed only after the receiver."""

    def __init__(out self, index: Pointer[GeospatialIndex, Self.origin], executor: ArcPointer[_Spawned]):
        """Binds an index to an executor.

        Args:
            index: The index every verb addresses.
            executor: The `usearch_executor_t` every verb is submitted to.
        """
        self.index = index
        self.executor = executor

    def reserve(self, entries: Int) -> Deferred[_GeospatialReserveCall, Self.origin]:
        """Submits `GeospatialVerbs.reserve`. Calls `usearch_geospatial_reserve`."""
        return {
            self.index[].shared[].library,
            _GeospatialReserveCall(entries),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def clear(self) -> Deferred[_GeospatialClearCall, Self.origin]:
        """Submits `GeospatialVerbs.clear`. Calls `usearch_geospatial_clear`."""
        return {
            self.index[].shared[].library,
            _GeospatialClearCall(),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def describe(self) -> Deferred[_GeospatialDescribeCall, Self.origin]:
        """Submits `GeospatialVerbs.describe`. Calls `usearch_geospatial_describe`."""
        return {
            self.index[].shared[].library,
            _GeospatialDescribeCall(),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def insert[
        keys_origin: ImmOrigin, observations_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        keys: Span[Key, keys_origin],
        observations: Span[GeospatialObservation, observations_origin],
        config: DenseInsertConfig[progress_origin, stats_origin] = DenseInsertConfig(),
    ) -> Deferred[
        _GeospatialInsertCall,
        ImmOrigin(
            origin_of(
                _anchor[Self.origin](),
                _anchor[keys_origin](),
                _anchor[observations_origin](),
                _anchor[progress_origin](),
                _anchor[stats_origin](),
            )
        ),
    ]:
        """Submits `GeospatialVerbs.insert`; the keys, observations and telemetry slot must stay allocated and unchanged until
        final. Calls `usearch_geospatial_insert`."""
        return {
            self.index[].shared[].library,
            _insert_call(keys, observations, config),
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
        config: GeospatialRefineConfig[
            progress_origin, stats_origin, plan_origin, phase_origin, index_origin
        ] = GeospatialRefineConfig(),
    ) -> Deferred[
        _GeospatialRefineCall,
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
        """Submits `GeospatialVerbs.refine`; the telemetry, plan and phase slots must stay allocated and unchanged until final.
        Calls `usearch_geospatial_refine`."""
        return {
            self.index[].shared[].library,
            _refine_call(config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def refine_plan_finish(
        self, ref plan: GeospatialRefinePlan[_]
    ) -> Deferred[_GeospatialRefinePlanFinishCall, ImmOrigin(origin_of(_anchor[Self.origin](), plan))]:
        """Submits `GeospatialVerbs.refine_plan_finish`. Calls `usearch_geospatial_refine_plan_finish`."""
        return {
            self.index[].shared[].library,
            _GeospatialRefinePlanFinishCall(plan.handle.address),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def health(self) -> Deferred[_GeospatialHealthCall, Self.origin]:
        """Submits `GeospatialVerbs.health`. Calls `usearch_geospatial_health`."""
        return {
            self.index[].shared[].library,
            _GeospatialHealthCall(),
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
        _GeospatialSampleCall[ImmOrigin(origin_of(arena))],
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
        """Submits `GeospatialVerbs.sample`; the shown keys, focus and arena must stay allocated and unchanged until final.
        Calls `usearch_geospatial_sample`."""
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
        queries: Span[GeospatialObservation, queries_origin],
        wanted: Int,
        mut arena: Arena,
        config: GeospatialSearchConfig[predicate_origin, progress_origin, stats_origin] = GeospatialSearchConfig(),
    ) -> Deferred[
        _GeospatialSearchCall[ImmOrigin(origin_of(arena))],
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
        """Submits `GeospatialVerbs.search`; the queries, telemetry slot and arena must stay allocated and unchanged until final.
        Calls `usearch_geospatial_search`."""
        return {
            self.index[].shared[].library,
            _search_call[ImmOrigin(origin_of(arena))](queries, wanted, arena._handle, config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def within[
        queries_origin: ImmOrigin, predicate_origin: ImmOrigin, progress_origin: MutOrigin, stats_origin: MutOrigin, //
    ](
        self,
        queries: Span[GeospatialObservation, queries_origin],
        metres: Float64,
        mut arena: Arena,
        config: GeospatialWithinConfig[predicate_origin, progress_origin, stats_origin] = GeospatialWithinConfig(),
    ) -> Deferred[
        _GeospatialWithinCall[ImmOrigin(origin_of(arena))],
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
        """Submits `GeospatialVerbs.within`; the queries, telemetry slot and arena must stay allocated and unchanged until final.
        Calls `usearch_geospatial_within`."""
        return {
            self.index[].shared[].library,
            _within_call[ImmOrigin(origin_of(arena))](queries, metres, arena._handle, config),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def count(self, key: Key) -> Deferred[_GeospatialCountCall, Self.origin]:
        """Submits `GeospatialVerbs.count`. Calls `usearch_geospatial_count`."""
        return {
            self.index[].shared[].library,
            _GeospatialCountCall(key),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def get(self, key: Key, mut arena: Arena) -> Deferred[_GeospatialGetCall[ImmOrigin(origin_of(arena))], Self.origin]:
        """Submits `GeospatialVerbs.get`; the arena must stay allocated and unchanged until final. Calls `usearch_geospatial_get`.
        """
        return {
            self.index[].shared[].library,
            _GeospatialGetCall[ImmOrigin(origin_of(arena))](key, arena._handle),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def save[
        path_origin: ImmOrigin, //
    ](self, path: StringSpan[path_origin]) -> Deferred[
        _GeospatialSaveCall, ImmOrigin(origin_of(_anchor[Self.origin](), _anchor[path_origin]()))
    ]:
        """Submits `GeospatialVerbs.save`; the path must stay allocated and unchanged until final. Calls `usearch_geospatial_save`.
        """
        return {
            self.index[].shared[].library,
            _GeospatialSaveCall(BytesView.of(path).arguments()),
            self.index[].shared[].address,
            self.executor[].address,
        }

    def save_buffer(
        self, mut arena: Arena
    ) -> Deferred[_GeospatialSaveBufferCall[ImmOrigin(origin_of(arena))], Self.origin]:
        """Submits `GeospatialVerbs.save_buffer`; the arena must stay allocated and unchanged until final.
        Calls `usearch_geospatial_save_buffer`."""
        return {
            self.index[].shared[].library,
            _GeospatialSaveBufferCall[ImmOrigin(origin_of(arena))](arena._handle),
            self.index[].shared[].address,
            self.executor[].address,
        }


struct GeospatialCursor[origin: ImmOrigin]:
    """A walk over the index contents - `usearch_geospatial_cursor_t`.

    Export, migration, and visualization feed off it. It uses the index, so the index cannot be
    released while it lives, and it keeps no executor: its pulls run on the calling thread, or
    block on the executor `on` names for each of them.

    Parameters:
        origin: The index, which the cursor views.
    """

    var index: ArcPointer[_Opened]
    """The `usearch_geospatial_index_t` the cursor was opened on, which every pull names again, freed only after it."""
    var address: Address
    """The `usearch_geospatial_cursor_t` this struct owns."""

    def __init__(
        out self,
        index: ArcPointer[_Opened],
        starts_count: Int,
        starts: Optional[Pointer[Key, ImmUntrackedOrigin]],
    ) raises Error:
        """Opens a cursor over `index`. Calls `usearch_geospatial_cursor_init`.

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
                created.unsafe_origin_cast[MutUntrackedOrigin](),
                outcome.unsafe_origin_cast[MutUntrackedOrigin](),
                index[].address,
                NULL_ADDRESS,
                c_size_t(starts_count),
                starts,
            ),
            index[].library.symbols().geospatial_cursor_init,
        )
        index[].library._check(written_in(outcome), "usearch_geospatial_cursor_init")
        self.index = index
        self.address = written_in(created)

    def __deinit__(deinit self):
        """Releases the cursor, then lets go of the index. Calls `usearch_geospatial_cursor_free`."""
        self.index[].library.symbols().geospatial_cursor_free(self.address)
        _ = self.index^

    def next_keys(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena, skipping their links.
        Calls `usearch_geospatial_cursor_next`.

        Args:
            wanted: The upper bound on keys this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self._next(
            _GeospatialCursorNextCall[ImmOrigin(origin_of(arena))](self.address, False, wanted, arena._handle),
            NULL_ADDRESS,
        )

    def next_links(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena, each with the keys it links to.
        Calls `usearch_geospatial_cursor_next`.

        Args:
            wanted: The upper bound on entries this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys and their links, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self._next(
            _GeospatialCursorNextCall[ImmOrigin(origin_of(arena))](self.address, True, wanted, arena._handle),
            NULL_ADDRESS,
        )

    def on(ref self, ref executor: Executor) -> GeospatialCursorOn[Self.origin, ImmOrigin(origin_of(self, executor))]:
        """The receiver whose pulls block on `executor`, named again for every pull. Binding-only.

        Args:
            executor: The executor every pull runs on; its kind must match the index's residency.

        Returns:
            A receiver viewing the cursor and the executor, which neither may outlive.
        """
        comptime combined = ImmOrigin(origin_of(self, executor))
        return GeospatialCursorOn[Self.origin, combined](
            Pointer[GeospatialCursor[Self.origin], combined](to=self),
            executor.shared,
        )

    def _next[C: Call](self, var call: C, executor: Address) raises Error -> C.Result:
        """One blocking pull on `executor`, or on the calling thread for `NULL_ADDRESS`."""
        return _block(self.index[].library, call^, self.index[].address, executor)


struct GeospatialCursorOn[cursor_origin: ImmOrigin, origin: ImmOrigin]:
    """A cursor's pulls blocking on one executor, as `GeospatialCursor.on` makes them. Binding-only.

    Parameters:
        cursor_origin: The index the cursor views.
        origin: The cursor and the executor, which this receiver views.
    """

    var cursor: Pointer[GeospatialCursor[Self.cursor_origin], Self.origin]
    """The cursor every pull advances."""
    var executor: ArcPointer[_Spawned]
    """The `usearch_executor_t` every pull runs on, freed only after the receiver."""

    def __init__(
        out self, cursor: Pointer[GeospatialCursor[Self.cursor_origin], Self.origin], executor: ArcPointer[_Spawned]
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
        links. Calls `usearch_geospatial_cursor_next`.

        Args:
            wanted: The upper bound on keys this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self.cursor[]._next(
            _GeospatialCursorNextCall[ImmOrigin(origin_of(arena))](self.cursor[].address, False, wanted, arena._handle),
            self.executor[].address,
        )

    def next_links(self, wanted: Int, mut arena: Arena) raises Error -> DenseBatch[ImmOrigin(origin_of(arena))]:
        """Copies up to `wanted` next keys into a passed arena on the bound executor, each with the
        keys it links to. Calls `usearch_geospatial_cursor_next`.

        Args:
            wanted: The upper bound on entries this pull writes.
            arena: The arena to rewind and refill, which the batch views; a failed call leaves it valid.

        Returns:
            The keys and their links, read in place from the arena; an empty batch once the walk is exhausted.

        Raises:
            `Error` if the engine refuses the copy.
        """
        return self.cursor[]._next(
            _GeospatialCursorNextCall[ImmOrigin(origin_of(arena))](self.cursor[].address, True, wanted, arena._handle),
            self.executor[].address,
        )


# endregion Index

# region Reshard


def geospatial_reshard[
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
    sources: Span[GeospatialIndex, sources_origin],
    targets: Span[GeospatialIndex, targets_origin],
    config: GeospatialReshardConfig[
        progress_origin, stats_origin, plan_origin, phase_origin, indexes_origin
    ] = GeospatialReshardConfig(),
) raises Error -> DenseRefineReport:
    """Moves the entries of `sources` into `targets`, keeping their links, then runs a round on every
    target that took entries. Calls `usearch_geospatial_reshard`.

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
        _GeospatialReshardCall(sources, targets, config),
        NULL_ADDRESS,
        executor.shared[].address,
    )


def geospatial_reshard_deferred[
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
    sources: Span[GeospatialIndex, sources_origin],
    targets: Span[GeospatialIndex, targets_origin],
    config: GeospatialReshardConfig[
        progress_origin, stats_origin, plan_origin, phase_origin, indexes_origin
    ] = GeospatialReshardConfig(),
) -> Deferred[
    _GeospatialReshardCall,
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
    """Submits `geospatial_reshard` to `executor`, answering a `Deferred` at once; the indexes and slots
    must stay allocated and unchanged until final. Calls `usearch_geospatial_reshard`."""
    return {
        executor.shared[].library,
        _GeospatialReshardCall(sources, targets, config),
        NULL_ADDRESS,
        executor.shared[].address,
    }


def geospatial_reshard_plan_finish(
    executor: Executor, plan: GeospatialReshardPlan[_]
) raises Error -> DenseRefineReport:
    """Closes a reshard plan and reopens every index it names; a refused call leaves the plan live for
    another try.
    Calls `usearch_geospatial_reshard_plan_finish`.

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
        _GeospatialReshardPlanFinishCall(plan.handle.address),
        NULL_ADDRESS,
        executor.shared[].address,
    )


def geospatial_reshard_plan_finish_deferred(
    ref executor: Executor, ref plan: GeospatialReshardPlan[_]
) -> Deferred[_GeospatialReshardPlanFinishCall, ImmOrigin(origin_of(executor, plan))]:
    """Submits `geospatial_reshard_plan_finish` to `executor`, answering a `Deferred` at once.
    Calls `usearch_geospatial_reshard_plan_finish`."""
    return {
        executor.shared[].library,
        _GeospatialReshardPlanFinishCall(plan.handle.address),
        NULL_ADDRESS,
        executor.shared[].address,
    }


# endregion Reshard

# region Metadata


def _read_metadata(
    executor: Executor, verb: GeospatialMetadataRead, source: BytesView[ImmUntrackedOrigin], detail: StaticString
) raises Error -> GeospatialMetadata:
    """The path and buffer forms share one argument layout, differing only in the verb."""
    var described = stack_allocation[1, GeospatialMetadata]()
    described[unsafe_offset=0] = GeospatialMetadata()
    var outcome = stack_allocation[1, Outcome]()
    outcome[unsafe_offset=0] = Outcome()
    _cross(
        GeospatialMetadataReadArguments(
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


def geospatial_metadata_read[
    path_origin: ImmOrigin, //
](executor: Executor, path: StringSpan[path_origin]) raises Error -> GeospatialMetadata:
    """Reads a checkpoint's connectivity without loading it. Calls `usearch_geospatial_metadata_read`.

    Parameters:
        path_origin: The path bytes' origin, inferred from the argument.

    Args:
        executor: The executor the read runs on; it also supplies its queues.
        path: The manifest of a sharded checkpoint, or a single monolith.

    Returns:
        The connectivity the checkpoint froze.

    Raises:
        `Error` if the checkpoint cannot be opened or its header cannot be decoded.
    """
    return _read_metadata(
        executor,
        executor.shared[].library.symbols().geospatial_metadata_read,
        BytesView.of(path).arguments(),
        "usearch_geospatial_metadata_read",
    )


def geospatial_metadata_read_buffer[
    buffer_origin: ImmOrigin, //
](executor: Executor, buffer: Span[UInt8, buffer_origin]) raises Error -> GeospatialMetadata:
    """Reads a serialized monolith's connectivity without loading it.
    Calls `usearch_geospatial_metadata_read_buffer`.

    Parameters:
        buffer_origin: The source bytes' origin, inferred from the argument.

    Args:
        executor: The executor the read runs on; it also supplies its queues.
        buffer: Source holding one serialized monolith.

    Returns:
        The connectivity the monolith froze.

    Raises:
        `Error` if the bytes cannot be decoded.
    """
    return _read_metadata(
        executor,
        executor.shared[].library.symbols().geospatial_metadata_read_buffer,
        BytesView.of(buffer).arguments(),
        "usearch_geospatial_metadata_read_buffer",
    )


# endregion Metadata
