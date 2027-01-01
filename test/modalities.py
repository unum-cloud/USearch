"""Sequence, shapes and geospatial indexes, the modalities beside the dense one.

Each binding verb forwards to the C library and raises whatever its outcome says, so these tests
accept the library's statuses where a build or a machine cannot serve a request.

Run:
    python -m pytest test/modalities.py -v

File: test/modalities.py
Author: Ash Vardanian
Date: November 12, 2026
"""

import contextlib
from functools import partial
from operator import attrgetter
from threading import Thread
from time import sleep

import numpy as np
import numpy.typing as npt
import pytest
from base import INSERTABLE_RESIDENCIES, built_without, executor_on, init_on, requires_member, stream_key

from usearch import (
    Arena,
    CancelledError,
    CapacityOverflowError,
    ConfigMismatchError,
    ContendedError,
    Error,
    Executor,
    GeospatialIndex,
    GeospatialIndexDescription,
    GeospatialRefinePlan,
    GeospatialRelation,
    GeospatialReshardPlan,
    InvalidArgumentError,
    NVMEClass,
    On,
    Phase,
    RefineReport,
    RefineVerdict,
    Residency,
    Sample,
    SequenceIndex,
    SequenceIndexDescription,
    SequenceMetric,
    SequenceRefinePlan,
    SequenceReshardPlan,
    ShapesIndex,
    ShapesIndexDescription,
    ShapesMetric,
    ShapesRefinePlan,
    ShapesReshardPlan,
    Status,
    Traversal,
    UninitializedError,
    UnsupportedError,
)
from usearch.keys import keys_to_integers

DEFAULTS = {
    SequenceIndex: SequenceMetric.UTF8_CONTAINMENT,
    ShapesIndex: ShapesMetric.CHAMFER,
    GeospatialIndex: GeospatialRelation,
}
"""What each modality's bare `init_ram()` needs the build to hold: its default metric, or any geospatial relation."""

MODALITIES = [
    pytest.param(modality, marks=requires_member(member), id=modality.__name__) for modality, member in DEFAULTS.items()
]
"""Every modality, each skipped where the build cannot serve its bare `init_ram()`."""

PLANS = {
    SequenceIndex: (SequenceRefinePlan, SequenceReshardPlan),
    ShapesIndex: (ShapesRefinePlan, ShapesReshardPlan),
    GeospatialIndex: (GeospatialRefinePlan, GeospatialReshardPlan),
}
"""The refine and reshard plan types each modality's verbs take."""


def observations(latitudes: list[float], longitudes: list[float]) -> npt.NDArray[np.float64]:
    """An (N, 11) float64 batch placing each observation at a position, every other field unrecorded."""
    batch = np.full((len(latitudes), 11), np.nan)
    batch[:, 0], batch[:, 1] = latitudes, longitudes
    return batch


def entries(modality: type, count: int, seed: int) -> object:
    """A batch of `count` random entries of `modality`, in the form its `insert` takes."""
    generator = np.random.default_rng(seed)
    if modality is SequenceIndex:
        return [
            bytes(generator.integers(97, 123, size=int(generator.integers(8, 17)), dtype=np.uint8))
            for _ in range(count)
        ]
    if modality is ShapesIndex:
        return [generator.random((int(generator.integers(4, 13)), 3), dtype=np.float32) for _ in range(count)]
    return observations(generator.uniform(-60, 60, count).tolist(), generator.uniform(-180, 180, count).tolist())


def build(modality: type, count: int, executor, *, first_key: int = 0, seed: int):
    """A host index of `modality` holding `count` random entries under consecutive keys from `first_key`."""
    index = modality.init_ram()
    index.on(executor).insert(np.arange(first_key, first_key + count), entries(modality, count, seed))
    return index


@pytest.mark.parametrize("modality", list(DEFAULTS), ids=attrgetter("__name__"))
def test_direct_construction_of_a_modality_is_refused(modality: type):
    """No modality is built by calling its type, only through its factories."""
    with pytest.raises(TypeError):
        modality()


@pytest.mark.parametrize(
    ("index", "description"),
    [
        pytest.param(
            lambda: SequenceIndex.init_ram(),
            SequenceIndexDescription,
            marks=requires_member(SequenceMetric.UTF8_CONTAINMENT),
            id="SequenceIndex",
        ),
        pytest.param(
            lambda: ShapesIndex.init_ram(ShapesMetric.HAUSDORFF),
            ShapesIndexDescription,
            marks=requires_member(ShapesMetric.HAUSDORFF),
            id="ShapesIndex",
        ),
        pytest.param(
            lambda: GeospatialIndex.init_ram(),
            GeospatialIndexDescription,
            marks=requires_member(GeospatialRelation),
            id="GeospatialIndex",
        ),
    ],
)
def test_init_ram_starts_empty(index, description: type):
    """A fresh host index describes itself as empty, on a CPU class, with its frozen settings."""
    created = index()
    described = created.describe()
    assert isinstance(described, description)
    assert described.size == len(created) == 0
    assert described.cpu_class is not None
    assert described.gpu_class is None


@requires_member(SequenceMetric.DNA_OVERLAP)
@requires_member(ShapesMetric.HAUSDORFF)
def test_init_ram_keeps_the_metric():
    """The metric a sequence or shapes index froze reads back as the enum it was given."""
    metadata = SequenceIndex.init_ram(SequenceMetric.DNA_OVERLAP).describe().metadata
    assert metadata.metric is SequenceMetric.DNA_OVERLAP
    assert metadata.classes == 4
    assert ShapesIndex.init_ram(ShapesMetric.HAUSDORFF).describe().metadata.metric is ShapesMetric.HAUSDORFF


@pytest.mark.parametrize(
    "modality",
    [
        pytest.param(
            modality,
            id=modality.__name__,
            marks=pytest.mark.skipif(built_without(member) is None, reason="built with the default member"),
        )
        for modality, member in DEFAULTS.items()
    ],
)
def test_init_ram_without_the_default_member_is_unsupported(modality: type):
    """A build leaving out what a bare `init_ram()` needs refuses it as unsupported, never as an unknown kind."""
    with pytest.raises(UnsupportedError):
        modality.init_ram()


def test_modality_enums_carry_the_library_spellings():
    """Every member is named by the library's dash-separated spelling of its value, in value order."""
    spellings = {
        SequenceMetric: "protein-alignment dna-overlap utf8-containment",
        ShapesMetric: (
            "chamfer hausdorff gromov-wasserstein wasserstein-procrustes "
            "warping-procrustes protein-superposition rna-superposition"
        ),
    }
    for enum, spelled in spellings.items():
        assert sorted(enum, key=int) == list(enum)
        assert {member.name for member in enum} == {name.upper().replace("-", "_") for name in spelled.split()}


@pytest.mark.parametrize("modality", list(DEFAULTS), ids=attrgetter("__name__"))
def test_init_vram_surfaces_the_library_status(modality: type):
    """A VRAM index either opens on a GPU or raises the status the library answered, never one of the binding's."""
    try:
        index = modality.init_vram(devices=[0])
    except Error as refusal:
        status = refusal.status
    else:
        assert index.describe().gpu_class is not None
        return
    assert isinstance(status, Status)
    assert status not in (Status.SUCCESS, Status.DEFERRED)


@pytest.mark.parametrize("modality", MODALITIES)
def test_vram_constructors_name_their_devices(modality: type):
    """No VRAM constructor guesses a GPU: leaving `devices` out is a `TypeError`, and the library refuses none."""
    for construct in (
        modality.init_vram,
        partial(modality.load_vram, "absent.safegraphs"),
        partial(modality.load_vram_buffer, b""),
    ):
        with pytest.raises(TypeError):
            construct()
    with pytest.raises(InvalidArgumentError):
        modality.init_vram(devices=[])


@requires_member(SequenceMetric.UTF8_CONTAINMENT)
def test_sequence_search_finds_the_inserted_entry():
    """Every sequence searched for comes back first under its own key, at distance zero."""
    index = SequenceIndex.init_ram()
    index.insert([1, 2, 3], ["kitten", b"sitting", bytearray(b"mitten")])
    assert len(index) == index.describe().size == 3
    matches = index.search(["sitting"], 1, Arena())
    assert [(int(match.key), match.distance) for match in matches[0]] == [(2, 0)]


def nucleotide_similarities(match: int, near: int) -> npt.NDArray[np.int8]:
    """Scores `match` between equal nucleotides and `near` between `A` and `G`, zero elsewhere."""
    similarities = np.zeros((256, 256), dtype=np.int8)
    for nucleotide in b"ACGT":
        similarities[nucleotide, nucleotide] = match
    similarities[ord("A"), ord("G")] = similarities[ord("G"), ord("A")] = near
    return similarities


@requires_member(SequenceMetric.DNA_OVERLAP)
def test_sequence_overlap_scores_the_reverse_complement():
    """A query that is the reverse complement of a read finds that read first, at distance zero."""
    index = SequenceIndex.init_ram(SequenceMetric.DNA_OVERLAP)
    reads = [b"ACGTTGCAAGGCTTAACCGGTTACGATCGA", b"GGCTTAACCGGTTACGATCGATTTGCAGCA", b"T" * 30]
    index.insert([1, 2, 3], reads)
    matches = index.search([b"TGCTGCAAATCGATCGTAACCGGTTAAGCC"], 2, Arena())
    nearest = matches[0][0]
    assert (int(nearest.key), nearest.distance) == (2, 0)


@requires_member(SequenceMetric.PROTEIN_ALIGNMENT)
def test_sequence_alignment_ranks_by_similarities():
    """Under similarities where `A` and `G` are near, an `A` to `G` substitution ranks above an `A` to `C` one."""
    index = SequenceIndex.init_ram(SequenceMetric.PROTEIN_ALIGNMENT, similarities=nucleotide_similarities(4, 3), gap=4)
    index.insert([1, 2], [b"GCGTTGCAACGT", b"CCGTTGCAACGT"])
    matches = index.search([b"ACGTTGCAACGT"], 2, Arena())
    nearest, next_nearest = matches[0]
    assert (int(nearest.key), int(next_nearest.key)) == (1, 2)
    assert nearest.distance < next_nearest.distance


@requires_member(SequenceMetric.UTF8_CONTAINMENT)
def test_sequence_containment_finds_the_holding_text():
    """A substring of one entry finds that entry first, whatever its case, and takes no costs."""
    index = SequenceIndex.init_ram(SequenceMetric.UTF8_CONTAINMENT)
    index.insert(
        [1, 2],
        ["The Quick Brown Fox jumps over the lazy dog", "a journey of a thousand miles begins with a single step"],
    )
    matches = index.search(["BROWN FOX JUMPS"], 2, Arena())
    assert int(matches[0][0].key) == 1
    with pytest.raises(Error):
        SequenceIndex.init_ram(SequenceMetric.UTF8_CONTAINMENT, similarities=nucleotide_similarities(2, 0), gap=2)


@requires_member(SequenceMetric.UTF8_CONTAINMENT)
@pytest.mark.parametrize("short_query", ["", "abc", "abcd", "\u212a" * 4])
def test_sequence_containment_requires_a_window_in_every_query(short_query):
    """Queries under five folded bytes are refused."""
    index = SequenceIndex.init_ram(SequenceMetric.UTF8_CONTAINMENT)
    index.insert([1, 2, 3], ["cat", "abc", "café"])
    arena = Arena()
    with pytest.raises(InvalidArgumentError):
        index.search(["CAFÉ", short_query], 1, arena)

    matches = index.search(["CAFÉ"], 1, arena)
    assert keys_to_integers(np.asarray(matches.keys)[0]).tolist() == [3]
    assert np.asarray(matches.distances)[0, 0] == 0


@requires_member(SequenceMetric.DNA_OVERLAP)
def test_sequence_overlap_requires_two_windows_in_every_query():
    """Queries under thirteen letters are refused."""
    index = SequenceIndex.init_ram(SequenceMetric.DNA_OVERLAP)
    index.insert([1], ["GATTACACCGTAGCATTGCA"])
    with pytest.raises(InvalidArgumentError):
        index.search(["GATTACACCGTAG", "GATTACACCGTA"], 1, Arena())
    assert index.search(["GATTACACCGTAG"], 1, Arena())[0][0].distance < 0.5


@requires_member(ShapesMetric.CHAMFER)
def test_shapes_search_finds_the_inserted_entry(seed: int):
    """Shapes of different point counts share one batch, and each finds itself first."""
    generator = np.random.default_rng(seed)
    shapes = [generator.random((points, 3), dtype=np.float32) for points in (5, 9, 13)]
    index = ShapesIndex.init_ram()
    index.insert([1, 2, 3], shapes)
    assert len(index) == index.describe().size == 3
    matches = index.search(shapes[2], 1, Arena())
    assert [int(match.key) for match in matches[0]] == [3]


@requires_member(GeospatialRelation.NEAR)
def test_geospatial_search_finds_the_inserted_entry():
    """An observation searched for comes back first, at zero chord metres."""
    batch = observations([48.8566, 52.52, 40.7128], [2.3522, 13.405, -74.006])
    index = GeospatialIndex.init_ram()
    index.insert([1, 2, 3], batch)
    assert len(index) == index.describe().size == 3
    matches = index.search(batch[1], 1, Arena(), relation=GeospatialRelation.NEAR)
    assert [(int(match.key), match.distance) for match in matches[0]] == [(2, 0)]


@requires_member(GeospatialRelation.NEAR)
def test_geospatial_within_reports_only_the_entries_inside_the_radius():
    """Two observations a kilometre apart fall inside a two-kilometre radius, and a far one does not."""
    batch = observations([48.8566, 48.8656, 52.52], [2.3522, 2.3522, 13.405])
    index = GeospatialIndex.init_ram()
    index.insert([1, 2, 3], batch)
    report = index.within(batch[0], Arena(), metres=2000.0)
    keys, _ = report.query(0)
    assert sorted(keys_to_integers(np.asarray(keys)).tolist()) == [1, 2]


# region Refinement


@pytest.mark.parametrize("modality", MODALITIES)
def test_refine_reports_a_round_over_every_entry(modality: type, executor, seed: int):
    """A round reports what it did, its closing audit judging every entry, and leaves each entry findable."""
    index = build(modality, 64, executor, seed=seed)
    report = index.on(executor).refine()
    assert isinstance(report, RefineReport)
    assert isinstance(report.verdict, RefineVerdict)
    assert report.changed <= report.reselected
    assert report.reachability.audited == len(index) == 64
    assert 17 in index


@pytest.mark.parametrize("modality", MODALITIES)
def test_modality_refine_plan_resumes_and_finishes(modality: type, executor, seed: int):
    """A plan keeps a stopped round live for the next call, and the receiver closes it once, with the whole plan's
    report."""
    index = build(modality, 64, executor, seed=seed)
    plan = PLANS[modality][0]()
    with contextlib.suppress(CancelledError):
        index.on(executor).refine(plan=plan, progress=lambda completed, total: False)
    assert plan.phase is not Phase.DONE
    assert plan.completed <= plan.total
    index.on(executor).refine(plan=plan)
    assert plan.phase is Phase.DONE
    assert index.on(executor).refine_plan_finish(plan).reachability.audited == 64
    with pytest.raises(InvalidArgumentError):
        index.on(executor).refine_plan_finish(plan)


@pytest.mark.parametrize("modality", MODALITIES)
def test_refine_plan_needs_an_executor(modality: type):
    """A plan lives across calls on one executor, so a call on the calling thread cannot open one."""
    index = modality.init_ram()
    with pytest.raises(InvalidArgumentError):
        index.refine(plan=PLANS[modality][0]())


# endregion Refinement

# region Composition


@pytest.mark.parametrize("modality", MODALITIES)
def test_modality_reshard_gathers_every_source_into_the_target(modality: type, executor, seed: int):
    """Several sources into one target gather every entry there, and the other sources end empty and live."""
    first = build(modality, 32, executor, seed=seed)
    donors = [
        build(modality, 32, executor, first_key=32 * donor, seed=stream_key(seed, "donors", donor)) for donor in (1, 2)
    ]
    report = first.on(executor).reshard([first, *donors], [first])
    assert isinstance(report, RefineReport)
    assert len(first) == 96
    assert [40 in first, 80 in first] == [True, True]
    assert [len(donor) for donor in donors] == [0, 0]


@pytest.mark.parametrize("modality", MODALITIES)
def test_reshard_cuts_one_source_into_several_targets(modality: type, executor, seed: int):
    """One source into several targets cuts it between them, and the source stays live but empty."""
    source = build(modality, 64, executor, seed=seed)
    targets = [modality.init_ram() for _ in range(2)]
    report = source.on(executor).reshard([source], targets, seed=seed)
    assert isinstance(report, RefineReport)
    assert sum(len(target) for target in targets) == 64
    assert all(len(target) for target in targets)
    assert len(source) == 0


@pytest.mark.parametrize("modality", MODALITIES)
def test_reshard_cut_runs_through_a_plan_and_a_deferred_finish(modality: type, executor, seed: int):
    """A cut a stop interrupts keeps every entry moved, the next call naming the plan ends its rounds, and a deferred
    receiver closes it."""
    source = build(modality, 64, executor, seed=seed)
    targets = [modality.init_ram() for _ in range(2)]
    plan = PLANS[modality][1]()
    with contextlib.suppress(CancelledError):
        source.on(executor).reshard([source], targets, progress=lambda completed, total: False, plan=plan)
    assert sum(len(target) for target in targets) == 64
    assert plan.phase is not Phase.DONE
    source.on(executor).reshard([source], targets, plan=plan)
    assert plan.phase is Phase.DONE
    assert isinstance(source.deferred(executor).reshard_plan_finish(plan).wait(), RefineReport)


@pytest.mark.parametrize("modality", MODALITIES)
def test_reshard_recut_of_one_handle_is_unsupported(modality: type, executor, seed: int):
    """One index as its only source and target has a single shard to recut, which the library refuses."""
    index = build(modality, 16, executor, seed=seed)
    with pytest.raises(UnsupportedError):
        index.on(executor).reshard([index], [index])
    assert len(index) == 16


@pytest.mark.parametrize("modality", MODALITIES)
def test_reshard_refuses_malformed_lists_and_moves_nothing(modality: type, executor, seed: int):
    """Empty or repeated lists are malformed and a target holding foreign entries mismatches; every refusal leaves
    the entries where they were."""
    first = build(modality, 8, executor, seed=seed)
    second = build(modality, 8, executor, first_key=8, seed=stream_key(seed, "second"))
    with pytest.raises(InvalidArgumentError):
        first.on(executor).reshard([], [first])
    with pytest.raises(InvalidArgumentError):
        first.on(executor).reshard([first, first], [first])
    with pytest.raises(ConfigMismatchError):
        first.on(executor).reshard([first], [second])
    with pytest.raises(TypeError):
        first.on(executor).reshard([first, object()], [first])
    assert [len(first), len(second)] == [8, 8]


# endregion Composition

# region Iteration


@pytest.mark.parametrize("modality", MODALITIES)
def test_cursor_walks_every_entry_through_either_receiver(modality: type, executor, seed: int):
    """A cursor opened on the index and one opened through its blocking receiver walk the same keys, while the
    deferred receiver, whose pulls would block, opens none."""

    def walked(cursor, arena: Arena) -> list[int]:
        batches = []
        while batch := cursor.next(16, arena):
            batches.append(keys_to_integers(batch.keys))
        return np.concatenate(batches).tolist()

    index = build(modality, 64, executor, seed=seed)
    through_executor = index.on(executor).cursor()
    assert type(through_executor) is On
    assert sorted(walked(index.cursor(), Arena())) == list(range(64))
    assert walked(through_executor, Arena(executor, residency=Residency.RAM)) == walked(index.cursor(), Arena())
    assert not hasattr(index.deferred(executor), "cursor")


@pytest.mark.parametrize("modality", MODALITIES)
def test_closing_an_index_refuses_it_and_its_cursors(modality: type, executor, seed: int):
    """Leaving a `with` block closes the index, a second close does nothing, and C refuses every later verb on it and
    every pull from a cursor made before."""
    index = build(modality, 8, executor, seed=seed)
    cursor = index.cursor()
    with index:
        assert index.count(0) == 1
    index.close()
    with pytest.raises(UninitializedError):
        index.count(0)
    with pytest.raises(UninitializedError):
        cursor.next(8)


@pytest.mark.parametrize("modality", MODALITIES)
def test_sample_draws_stored_keys(modality: type, executor, seed: int):
    """Every draw names a stored key, placed in three dimensions, and the same seed draws the same keys."""
    index = build(modality, 64, executor, seed=seed)
    drawn = index.on(executor).sample(16, Arena(executor, residency=Residency.RAM), seed=seed)
    keys = keys_to_integers(drawn.keys).tolist()
    assert isinstance(drawn, Sample)
    assert 0 < len(keys) <= 16
    assert set(keys) <= set(range(64))
    assert np.asarray(drawn.coordinates).shape == (len(keys), 3)
    assert keys_to_integers(index.sample(16, Arena(), seed=seed).keys).tolist() == keys


@pytest.mark.parametrize("modality", MODALITIES)
def test_racing_batches_finish_on_two_shards(modality: type, seed: int):
    """Batches racing for turns on both shards never wait for each other, or the join times out."""
    batch = entries(modality, 24, seed)
    for _ in range(20):
        index = modality.init_ram(memory_domains=[0, 0])
        threads = [Thread(target=index.insert, args=([thread] * 24, batch), daemon=True) for thread in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert len(index) == 8 * 24


@pytest.mark.parametrize("modality", MODALITIES)
def test_nvme_view_counts_keys_only_with_a_key_table(modality: type, executor, tmp_path, seed: int):
    """An NVMe view holding no key table refuses key lookups rather than scanning, and one holding a table answers."""
    path = str(tmp_path / "index.safegraphs")
    build(modality, 16, executor, seed=seed).on(executor).save(path)
    disk = Executor.for_nvme(threads=1, nvme_class=NVMEClass.POSIX)
    with pytest.raises(UnsupportedError):
        modality.view_nvme(path, executor=disk).on(disk).count(3)
    assert modality.view_nvme(path, executor=disk, key_table_limit=1 << 20).on(disk).count(3) == 1


@pytest.mark.parametrize("residency", INSERTABLE_RESIDENCIES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_clear_beside_batches_opening_shards(modality: type, residency: Residency, seed: int):
    """A clear racing batches that outgrow their shards leaves an index that empties and fills again."""
    batch, executors = entries(modality, 8, seed), [executor_on(residency) for _ in range(4)]
    failures: list[Error] = []

    def insert(index, executor: Executor):
        for _ in range(12):
            try:
                index.on(executor).insert([1] * 8, batch)
            except (CapacityOverflowError, ContendedError):
                continue
            except Error as error:
                failures.append(error)

    for _ in range(3 if residency is Residency.VRAM else 20):
        index = init_on(residency, modality, shard_capacity=8)
        threads = [Thread(target=insert, args=(index, executor), daemon=True) for executor in executors]
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            with contextlib.suppress(ContendedError):
                index.clear()
        assert not failures
        index.clear()
        assert len(index) == 0
        index.on(executors[0]).insert([2] * 8, batch)
        assert (len(index), index.count(2)) == (8, 8)


@pytest.mark.parametrize("residency", INSERTABLE_RESIDENCIES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_emptied_source_takes_entries_again(modality: type, residency: Residency, seed: int):
    """An index cleared, refilled and then resharded into another one still takes insertions."""
    batch, executor = entries(modality, 2, seed), executor_on(residency)
    target, source = (init_on(residency, modality) for _ in range(2))
    source.on(executor).insert([1, 2], batch)
    source.clear()
    source.on(executor).insert([3, 4], batch)
    target.on(executor).insert([5, 6], batch)
    target.on(executor).reshard([target, source], [target])
    assert (len(target), len(source)) == (4, 0)
    source.on(executor).insert([7, 8], batch)
    assert (len(source), source.count(7)) == (2, 1)


@pytest.mark.parametrize("modality", MODALITIES)
def test_refused_reshard_leaves_its_sources_readable(modality: type, executor, seed: int):
    """A gather refused over its second source, which a live refine holds, leaves the first one answering searches."""
    target, source, held = (build(modality, 8, executor, first_key=8 * first, seed=seed) for first in range(3))
    plan = PLANS[modality][0]()
    with contextlib.suppress(CancelledError):
        held.on(executor).refine(plan=plan, progress=lambda completed, total: False)
    with pytest.raises(ContendedError):
        target.on(executor).reshard([target, source, held], [target])
    answers: list[int] = []
    search = Thread(
        target=lambda: answers.append(len(source.search(entries(modality, 8, seed), 1, Arena()))), daemon=True
    )
    search.start()
    search.join(timeout=30)
    assert answers == [8]
    assert [len(index) for index in (target, source, held)] == [8, 8, 8]


@pytest.mark.parametrize("residency", INSERTABLE_RESIDENCIES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_refilled_source_reuses_its_shards(modality: type, residency: Residency, seed: int):
    """An index filled over several shard generations and then emptied by a gather, again and again, keeps its
    shards."""
    batch, executor = entries(modality, 8, seed), executor_on(residency)
    source, target = init_on(residency, modality, shard_capacity=8), init_on(residency, modality)
    target.on(executor).insert([0] * 8, batch)
    shards = []
    for _ in range(3):
        for _ in range(5):
            source.on(executor).insert([1] * 8, batch)
        target.on(executor).reshard([target, source], [target])
        shards.append(source.describe().shards_count)
    assert (len(source), len(target)) == (0, 8 + 3 * 40)
    assert shards == [2, 2, 2]


@pytest.mark.parametrize("residency", INSERTABLE_RESIDENCIES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_gathers_beside_insertions_keep_every_entry(modality: type, residency: Residency, seed: int):
    """Entries inserted into a source while it is gathered land once, in the source or in the target."""
    batch, executors = entries(modality, 4, seed), [executor_on(residency) for _ in range(3)]
    # A full source opens shards beside the gathers, which drop them again once they emptied it.
    source, target = init_on(residency, modality, shard_capacity=8), init_on(residency, modality)
    target.on(executors[0]).insert([0] * 4, batch)

    def insert(key: int, executor: Executor):
        for _ in range(16):
            while True:
                # A batch overflows when the other thread took the room it was routed into.
                with contextlib.suppress(ContendedError, CapacityOverflowError):
                    source.on(executor).insert([key] * 4, batch)
                    break
                sleep(0.001)

    threads = [Thread(target=insert, args=(key, executors[key]), daemon=True) for key in (1, 2)]
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        with contextlib.suppress(ContendedError):
            target.on(executors[0]).reshard([target, source], [target])
    target.on(executors[0]).reshard([target, source], [target])
    assert len(source) == 0
    assert [target.count(key) for key in (0, 1, 2)] == [4, 64, 64]


@requires_member(GeospatialRelation.NEAR)
@pytest.mark.parametrize("traversal", list(Traversal), ids=attrgetter("name"))
def test_within_beside_insertions_and_clears_returns_whole_batches(traversal: Traversal, seed: int):
    """A containment beside insertions and clears sees every batch on all its shards or on none.

    A walk promises this only here: a shard holds 12 entries at most, so the 24 candidates a walk keeps never fill, and
    it goes on until it saw every entry.
    """
    # One accurate entry a batch stands on the query, and the rest are in reach by accuracy alone.
    batch = observations([48.86] + [48.861] * 7, [2.34] * 8)
    batch[:, 3] = [0.0] + [500.0] * 7
    queries, executor, partial = batch[[0] * 64], Executor.for_ram(threads=1), []

    def change(index: GeospatialIndex):
        for _ in range(3):
            with contextlib.suppress(ContendedError):
                index.on(executor).insert([1] * 8, batch)
            with contextlib.suppress(ContendedError):
                index.clear()

    for _ in range(300):
        index = GeospatialIndex.init_ram(memory_domains=[0, 0])
        changes = Thread(target=change, args=(index,), daemon=True)
        changes.start()
        while changes.is_alive():
            with contextlib.suppress(ContendedError):
                found = index.within(queries, Arena(), metres=10.0, traversal=traversal)
                partial += [len(found.query(row)[0]) for row in range(len(queries)) if len(found.query(row)[0]) % 8]
    assert not partial


@requires_member(GeospatialRelation.NEAR)
def test_within_reaches_the_inaccurate_entries_a_reshard_moved(executor):
    """Entries 111 m away, within 10 m by their 500 m accuracy alone, stay in reach once gathered and once cut."""
    batch = observations([48.86] + [48.861] * 8, [2.34] * 9)
    batch[:, 3] = [0.0] + [500.0] * 8
    source, gathered, *parts = (GeospatialIndex.init_ram() for _ in range(4))

    def reached(index: GeospatialIndex) -> int:
        return len(index.within(batch[:1], Arena(), metres=10.0, traversal=Traversal.SCAN).query(0)[0])

    source.on(executor).insert(np.arange(8), batch[1:])
    gathered.on(executor).reshard([gathered, source], [gathered])
    assert reached(gathered) == 8
    gathered.on(executor).reshard([gathered], parts)
    assert sum(map(reached, parts)) == 8


# endregion Iteration

# region Terrain


def ridge_terrain(ridge_metres: float) -> dict:
    """A one-degree grid around Paris, flat at sea level but for one row of `ridge_metres` at latitude 48.861."""
    heights = np.zeros((101, 101), dtype=np.float32)
    heights[39] = ridge_metres
    return {
        "heights": heights,
        "north_latitude_degrees": 48.9,
        "west_longitude_degrees": 2.3,
        "row_step_degrees": 0.001,
        "column_step_degrees": 0.001,
    }


def visible_keys(index: GeospatialIndex, query: npt.NDArray[np.float64]) -> list[int]:
    """The keys `within` reports in sight of `query` inside two kilometres."""
    keys, _ = index.within(query, Arena(), metres=2000.0, relation=GeospatialRelation.VISIBLE).query(0)
    return sorted(keys_to_integers(np.asarray(keys)).tolist())


@requires_member(GeospatialRelation.VISIBLE)
def test_terrain_blocks_the_sight_lines_it_crosses():
    """Two observers a kilometre apart see each other over flat ground, while a ridge between them hides each from the
    other, whether the grid is read in place or filled through a callback."""
    batch = observations([48.8566, 48.8656], [2.3522, 2.3522])
    batch[:, 2] = 10.0
    flat, ridged = ridge_terrain(0.0), ridge_terrain(500.0)
    grid = ridged.pop("heights")

    def fill(first_row: int, first_column: int, window: memoryview) -> None:
        rows, columns = window.shape
        heights = np.asarray(window)
        heights[:] = grid[first_row : first_row + rows, first_column : first_column + columns]

    filled = {**ridged, "callback": fill, "rows": grid.shape[0], "columns": grid.shape[1]}
    ridged["heights"] = grid
    for terrain, expected in ((flat, [1, 2]), (ridged, [1]), (filled, [1])):
        index = GeospatialIndex.init_ram(terrain=terrain)
        index.insert([1, 2], batch)
        assert visible_keys(index, batch[0]) == expected


# endregion Terrain
