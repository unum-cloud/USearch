"""Measuring what a built index actually retrieves.

The oracle is NumKong: it computes distances in the same metric vocabulary and the same kernel
family the index dispatches to, so a recall number compares like with like. NumPy stays for
generation and for the top-k selection, where NumKong has no `argsort` and precision is moot.

File: python/usearch/eval.py
Author: Ash Vardanian
Date: June 7, 2023
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from time import perf_counter_ns
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

import numkong as nk
from usearch import Arena, DenseIndex, DenseMetric, DenseTraversalStats, On
from usearch.keys import integers_to_keys, keys_to_integers

__all__: list[str] = [
    "SearchStats",
    "exact_matches",
    "index_keys",
    "integers_to_keys",
    "keys_to_integers",
    "measure_seconds",
    "random_vectors",
    "self_recall",
]
"""`integers_to_keys` and `keys_to_integers` are re-exported so a caller reaching for the recall
harness finds the identity bridge beside it."""

_NUMKONG_METRICS: dict[DenseMetric, Literal["dot", "angular", "euclidean", "hamming", "jaccard"]] = {
    DenseMetric.INNER: "dot",
    DenseMetric.ANGULAR: "angular",
    DenseMetric.EUCLIDEAN: "euclidean",
    DenseMetric.HAMMING: "hamming",
    DenseMetric.JACCARD: "jaccard",
}
"""The NumKong spelling of every metric the index scores, which the two libraries share."""

_BITWISE_METRICS: tuple[DenseMetric, ...] = (DenseMetric.HAMMING, DenseMetric.JACCARD)
"""Metrics over packed bits, where generation produces bit vectors rather than gaussians."""

_DESCENDING_METRICS: tuple[DenseMetric, ...] = (DenseMetric.INNER,)
"""NumKong scores `dot` as the raw dot product while the index scores `inner` as `1 - dot`, so the
two rank a candidate list in opposite directions. Every other metric agrees on direction, and
ranking is all an oracle needs - a monotone difference in magnitude changes no ordering."""


def random_vectors(
    count: int,
    dimensions: int,
    *,
    metric: DenseMetric = DenseMetric.ANGULAR,
    seed: int = 0,
) -> npt.NDArray[np.generic]:
    """Reproducible rows for the given metric: `float32`, or packed `uint8` bits for a bitwise one, hence the generic dtype.

    Bitwise metrics get packed bits, where *dimensions* counts bits rather than scalars;
    everything else gets unit-norm gaussians, which sit in the representable range of every
    quantization the index offers. The *seed* fixes the draw, so a failure reproduces.
    """
    generator = np.random.default_rng(seed)
    if metric in _BITWISE_METRICS:
        bits = generator.integers(2, size=(count, dimensions), dtype=np.uint8)
        return np.packbits(bits, axis=1, bitorder="little")

    rows = generator.standard_normal((count, dimensions)).astype(np.float32)
    rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-10)
    return rows


def exact_matches(vectors, queries, wanted: int, *, metric: DenseMetric = DenseMetric.ANGULAR) -> npt.NDArray[np.intp]:
    """Brute-force ground truth, scored by the kernels the index itself dispatches to.

    Scores the ``(Q, dimensions)`` queries against the ``(N, dimensions)`` matrix the index was
    built over, in the index's own metric, and returns a ``(Q, wanted)`` matrix of row offsets
    into *vectors*, nearest first.
    """
    metric_name, wanted = _NUMKONG_METRICS[metric], min(wanted, len(vectors))
    matches = np.empty((len(queries), wanted), dtype=np.intp)
    packed_dtype = "uint1" if metric in _BITWISE_METRICS else None
    # Scoring a block of queries at a time caps the distance matrix near 128 MiB at any query count.
    block = max(1, 2**24 // max(len(vectors), 1))
    for start in range(0, len(queries), block):
        scores = np.asarray(
            nk.cdist(queries[start : start + block], vectors, metric_name, dtype=packed_dtype, out_dtype="float64")
        )
        if metric in _DESCENDING_METRICS:
            np.negative(scores, out=scores)
        partitioned = np.argpartition(scores, wanted - 1, axis=1)
        candidates = partitioned[:, :wanted]
        ordering = np.take_along_axis(scores, candidates, axis=1).argsort(axis=1)
        matches[start : start + block] = np.take_along_axis(candidates, ordering, axis=1)
    return matches


@dataclass
class SearchStats:
    """What one or more search runs cost, and how much of the truth they found.

    Recall is the share of queries whose true nearest neighbor came back. Efficiency is the
    share of the index a query did not have to score: highest when one distance sufficed,
    zero when every vector was visited, as in an exact scan.
    """

    index_size: int
    count_queries: int
    count_matches: int
    visited_members: int
    computed_distances: int

    @property
    def mean_efficiency(self) -> float:
        """The share of the index an average query did not have to score."""
        return 1 - float(self.computed_distances) / (self.count_queries * self.index_size)

    @property
    def mean_recall(self) -> float:
        """The share of queries whose true nearest neighbor came back."""
        return self.count_matches / self.count_queries


def index_keys(receiver: DenseIndex | On[DenseIndex], arena: Arena | None = None) -> npt.NDArray[np.uint8]:
    """Every identity the index holds, as a (size, 16) matrix, walked through one cursor.

    Each pull writes into *arena*, or into a fresh one when None, and runs where *receiver* runs:
    on the calling thread for the index, on the executor for ``index.on(executor)``.
    """
    cursor, batches = receiver.cursor(), [np.zeros((0, 16), dtype=np.uint8)]
    while batch := cursor.next(1024, arena):
        batches.append(np.array(batch.keys))
    return np.concatenate(batches, axis=0)


def self_recall(
    receiver: DenseIndex | On[DenseIndex],
    arena: Arena | None = None,
    sample: float | int = 1.0,
    count: int = 1,
    *,
    keys=None,
    vectors=None,
    expansion_factor: int = 0,
    stats: DenseTraversalStats | None = None,
) -> SearchStats:
    """Queries the index with its own vectors, which must find themselves.

    The weakest recall test there is, and the cheapest: it needs no ground truth. Use
    ``exact_matches`` when the question is how the index ranks against the exact answer.

    Every call runs where *receiver* runs, on the calling thread for the index and on the executor
    for ``index.on(executor)``, and every output lands in *arena*, made by that executor or by none,
    or in memory each result owns when None.
    The *sample* is a share when a float and a count when an integer, and *count* is how many
    matches each query retrieves. The *keys* default to everything the index holds and the
    *vectors* to what it stores under them; vectors come row for row with the keys they were
    inserted under, so supplying them without keys raises. The *stats* given here is what the
    returned telemetry reads off.
    """
    size = receiver.describe().size
    if size == 0:
        return SearchStats(0, 0, 0, 0, 0)

    if keys is None and vectors is not None:
        raise ValueError("vectors need the keys they were inserted under")

    keys = np.asarray(index_keys(receiver, arena) if keys is None else keys)
    if keys.ndim == 1:
        keys = integers_to_keys(keys)
    if vectors is not None:
        vectors = np.atleast_2d(np.asarray(vectors))
        if len(vectors) != len(keys):
            raise ValueError("keys and vectors differ in row count")
    wanted = int(ceil(len(keys) * sample)) if isinstance(sample, float) else sample
    if wanted != len(keys):
        chosen = np.random.default_rng(0).choice(len(keys), wanted, replace=False)
        keys = keys[chosen]
        vectors = None if vectors is None else vectors[chosen]
    if vectors is None:
        # `get` answers every entry under a key; one row each keeps queries aligned with keys.
        entries = (np.array(receiver.get(key, arena)) for key in keys)
        vectors = np.stack([rows[0] for rows in entries])

    stats = DenseTraversalStats() if stats is None else stats
    matches = receiver.search(vectors, count, arena, expansion_factor=expansion_factor, stats=stats)

    # All sixteen bytes take part, as string and UUID identities have no integer form.
    expected = np.ascontiguousarray(keys).view(np.uint64)
    found = np.ascontiguousarray(matches.keys).view(np.uint64)
    counts = np.asarray(matches.counts)
    returned = np.arange(found.shape[1]) < counts[:, None]
    count_matches = int(((found == expected[:, None]).all(axis=2) & returned).any(axis=1).sum())

    return SearchStats(
        index_size=size,
        count_queries=len(keys),
        count_matches=count_matches,
        visited_members=stats.visited_members,
        computed_distances=stats.computed_distances,
    )


def measure_seconds(callable_to_time: Callable[[], Any]) -> tuple[float, Any]:
    """Times one call with the monotonic clock, returning the seconds and whatever it returned."""
    before = perf_counter_ns()
    result = callable_to_time()
    return (perf_counter_ns() - before) / 1e9, result
