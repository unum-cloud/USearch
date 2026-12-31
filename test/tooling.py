"""Dataset serialization - the `fbin`, `ibin`, and `ivecs` formats `usearch.io` reads.

Run:
    python -m pytest test/tooling.py -v

File: test/tooling.py
Author: Ash Vardanian
Date: August 16, 2026
"""

import os
import struct
import uuid

import numpy as np
import pytest
from base import BATCH_SIZES, SETTINGS

from usearch.io import load_matrix, save_matrix


@pytest.mark.parametrize(("extension", "dtype"), [("fbin", np.float32), ("ibin", np.int32)])
@pytest.mark.parametrize("ndim", SETTINGS.dims)
@pytest.mark.parametrize("count", BATCH_SIZES)
def test_matrix_round_trip(tmp_path, seed: int, extension: str, dtype, ndim: int, count: int):
    """A matrix written in either format reads back identical."""
    generator = np.random.default_rng(seed)
    original = (
        generator.random((count, ndim)).astype(dtype)
        if dtype is np.float32
        else generator.integers(0, count + 1, size=(count, ndim)).astype(dtype)
    )
    path = str(tmp_path / f"matrix.{extension}")
    save_matrix(original, path)
    assert np.array_equal(original, load_matrix(path))
    os.remove(path)


@pytest.mark.parametrize("view", [False, True])
def test_matrix_slice_numpy_indices(tmp_path, view: bool):
    """Row indices can fit in int16 while their byte offsets and element counts do not."""
    matrix = np.arange(258 * 64, dtype=np.float32).reshape(258, 64)
    path = str(tmp_path / "matrix.fbin")
    save_matrix(matrix, path)
    loaded = load_matrix(path, start_row=np.int16(256), count_rows=np.int16(2), view=view)
    assert np.array_equal(loaded, matrix[256:])
    loaded = load_matrix(path, count_rows=np.int8(64), view=view)
    assert np.array_equal(loaded, matrix[:64])


@pytest.mark.parametrize("count", BATCH_SIZES)
def test_key_columns_round_trip(tmp_path, seed: int, count: int):
    """Keys save as one column of 64-bit or 128-bit little-endian integers, the files `--keys` reads."""
    identities = np.random.default_rng(seed).integers(0, 2**63, size=(count, 1), dtype=np.uint64)
    path = str(tmp_path / "keys.u64bin")
    save_matrix(identities, path)
    assert np.array_equal(identities, load_matrix(path))

    uuids = [uuid.UUID(int=int(identity) * 0x9E3779B97F4A7C15 + row) for row, identity in enumerate(identities[:, 0])]
    little_endian = np.frombuffer(b"".join(key.int.to_bytes(16, "little") for key in uuids), dtype=np.uint8)
    path = str(tmp_path / "keys.u128bin")
    save_matrix(little_endian.reshape(count, 16), path)
    loaded = load_matrix(path)
    assert loaded.shape == (count, 1)
    assert [uuid.UUID(int=int.from_bytes(row.tobytes(), "little")) for row in loaded[:, 0]] == uuids


def test_packed_bits_header_counts_bits(tmp_path):
    """A `.u1x8bin` header counts bits per row, as the tools read it, and its rows read back as bytes."""
    packed = np.array([[0xF0, 0x0F], [0xFF, 0x00]], dtype=np.uint8)
    path = str(tmp_path / "bits.u1x8bin")
    save_matrix(packed, path)
    with open(path, "rb") as file:
        assert struct.unpack("<ii", file.read(8)) == (2, 16)
    assert np.array_equal(packed, load_matrix(path))


def test_bf16_extension_reads_its_words(tmp_path):
    """A `.bf16bin` keeps its 16-bit words, which no NumPy dtype would decode."""
    words = np.array([[0x3F80, 0xBF80]], dtype=np.uint16)
    path = str(tmp_path / "words.bf16bin")
    save_matrix(words, path)
    assert np.array_equal(words, load_matrix(path))


def test_missing_matrix_raises(tmp_path):
    """A missing file is a `FileNotFoundError`, never a silent None."""
    with pytest.raises(FileNotFoundError):
        load_matrix(str(tmp_path / "absent.fbin"))
