"""Runs every Python block of `python/README.md` in order in one namespace, as a reader pasting them would.

The README leaves a few inputs to the reader, like the `queries` it searches for, which `given` supplies, and a
block naming hardware, a build member or a package this machine lacks is passed over, as the suites skip theirs.

Run:
    python -m pytest test/readme.py -v

File: test/readme.py
Author: Ash Vardanian
Date: December 5, 2026
"""

import os
import re
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from base import built_without

import usearch
from usearch import DenseIndex, GeospatialRelation, SequenceMetric, ShapesMetric
from usearch.keys import keys_to_integers

README = Path(__file__).parent.parent / "python" / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(), re.S)


def given(seed: int) -> dict[str, object]:
    """The inputs the README's blocks name without making, shaped as the 256-dimensional Quickstart index takes them,
    the attention `values` as the BF16 words its storage holds, drawn from `seed`."""
    generator = np.random.default_rng(seed)
    queries = generator.random((8, 256), dtype=np.float32)
    first, second, third, left, right = (DenseIndex.init_ram(256) for _ in range(5))
    for first_key, part in zip((0, 64, 128), (first, second, third), strict=True):
        part.insert(np.arange(first_key, first_key + 64), generator.random((64, 256), dtype=np.float32))
    return {
        "query": queries[0],
        "queries": queries,
        "rerank": lambda vector: None,
        "keys_to_integers": keys_to_integers,
        "first": first,
        "second": second,
        "third": third,
        "left": left,
        "right": right,
        "shown": [0, 1],
        "xyz": np.zeros((2, 3), dtype=np.float32),
        "near": [2],
        "rows": queries[:4],
        "query_tokens": generator.random((2 * 32, 128), dtype=np.float32),
        "values": (generator.random((10_000, 256), dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16),
        "context_keys": list(range(10_000)),
    }


def served(call) -> bool:
    """Whether `call` runs here rather than raising the status of a machine or build that cannot serve it."""
    try:
        call()
    except (usearch.UnsupportedError, usearch.DeviceError):
        return False
    return True


def unserved(block: str) -> str | None:
    """Why this machine or build cannot run `block`, or None when it can."""
    if "vram" in block and not served(usearch.Executor.for_vram):
        return "no GPU"
    if absent := [path for path in re.findall(r"/mnt/nvme\d+", block) if not os.path.exists(path)]:
        return f"no {', '.join(absent)}"
    if "import pyarrow" in block and find_spec("pyarrow") is None:
        return "no PyArrow"
    if "search_stream" in block and not served(
        lambda: DenseIndex.init_ram(2).search_stream(np.array([0.1, 0.2])).close()
    ):
        return "no search streams in this build"
    if "DenseIndex.view_ram" in block:
        source = DenseIndex.init_ram(2)
        source.insert([1], np.array([0.1, 0.2], dtype=np.float32))
        source.save("probe.safegraphs")
        if not served(lambda: DenseIndex.view_ram("probe.safegraphs")):
            return "no dense RAM views in this build"
    enums = {"SequenceMetric": SequenceMetric, "ShapesMetric": ShapesMetric, "GeospatialRelation": GeospatialRelation}
    named = re.findall(r"\b(SequenceMetric|ShapesMetric|GeospatialRelation)\.([A-Z0-9_]+)", block)
    members = [enums[kind][name] for kind, name in named]
    members += [GeospatialRelation] if "GeospatialIndex" in block else []
    return next(filter(None, map(built_without, members)), None)


def test_readme_blocks_run_in_order(tmp_path, monkeypatch, seed: int):
    """Every block runs after the ones above it, skipping only what this machine or build cannot serve."""
    monkeypatch.chdir(tmp_path)
    quickstart = np.random.default_rng(seed)
    monkeypatch.setattr(np.random, "randn", lambda *shape: quickstart.standard_normal(shape))  # the Quickstart's draws
    namespace = given(seed)
    ran = 0
    for block in BLOCKS:
        if unserved(block):
            continue
        exec(compile(block, str(README), "exec"), namespace)
        ran += 1
    assert ran, "every block of the README was skipped"
