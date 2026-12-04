"""Exact cosine search over immutable unit vectors."""
from __future__ import annotations

from math import isqrt
from tempfile import TemporaryFile

import numpy as np


def _pack(rows, directory, budget):
    from ._numba import PACKED_ROWS

    count, dim = rows.shape
    width = PACKED_ROWS * max(1, budget // (PACKED_ROWS * dim * 16))
    peaks = np.zeros(dim, np.float32)
    for start in range(0, count, width):
        peaks = np.maximum(peaks, np.abs(rows[start:start + width]).max(axis=0))
    if not count or not np.isfinite(peaks).all():
        return  # Keep the existing ordering for undefined cosine scores.

    scales = np.maximum(peaks / 127, np.finfo(np.float32).tiny)
    blocks = (count + PACKED_ROWS - 1) // PACKED_ROWS
    packed = np.lib.format.open_memmap(directory / "cosine-i8.npy", mode="w+", dtype=np.int8,
                                       shape=(blocks, dim, PACKED_ROWS))
    for start in range(0, count, width):
        chunk = rows[start:start + width]
        dest = packed[start // PACKED_ROWS:(start + width) // PACKED_ROWS]
        codes = np.zeros((len(dest), PACKED_ROWS, dim), np.int8)
        codes.reshape(-1, dim)[:len(chunk)] = np.rint(chunk.astype(np.float64) / scales)
        dest[:] = codes.swapaxes(1, 2)
    np.save(directory / "cosine-scales.npy", scales)


def workspace(conn):
    pages, = conn.execute("PRAGMA cache_size").fetchone()
    if pages < 0:
        return -pages * 1024
    return max(1, pages) * conn.execute("PRAGMA page_size").fetchone()[0]


def unit_rows(rows):
    lengths = np.linalg.norm(rows.astype(np.float64), axis=1, keepdims=True)
    unit = np.full_like(rows, np.nan)
    np.divide(rows, lengths, out=unit, where=np.isfinite(lengths) & (lengths > 0))
    return unit


class FloatMatrix:
    def __init__(self, keys, rows, packed=None):
        self.keys = keys
        self.rows = rows
        self.packed = packed

    @classmethod
    def read(cls, conn, dim, directory=None):
        count, = conn.execute("SELECT count(*) FROM vec_documents_float").fetchone()
        budget = workspace(conn)

        def allocate(name, shape, dtype):
            if directory is not None:
                return np.lib.format.open_memmap(directory / name, mode="w+", dtype=dtype, shape=shape)
            if count * (dim * 4 + 8) > budget:
                with TemporaryFile() as file:
                    return np.memmap(file, mode="w+", dtype=dtype, shape=shape)
            return np.empty(shape, dtype=dtype)

        keys = allocate("rowids.npy", (count,), np.int64)
        rows = allocate("cosine.npy", (count, dim), np.float32)
        cursor = conn.execute("SELECT rowid, embedding FROM vec_documents_float ORDER BY rowid")
        start = 0
        block = max(1, budget // (dim * 12 + 8))
        while batch := cursor.fetchmany(block):
            ids, blobs = zip(*batch)
            stop = start + len(batch)
            keys[start:stop] = ids
            rows[start:stop] = unit_rows(np.frombuffer(b"".join(blobs), np.float32).reshape(-1, dim))
            start = stop
        if directory is not None:
            _pack(rows, directory, budget)
        return cls(keys, rows)

    @classmethod
    def open(cls, directory):
        keys, rows = (np.load(directory / name, mmap_mode="r") for name in ("rowids.npy", "cosine.npy"))
        scales = directory / "cosine-scales.npy"
        packed = None
        if scales.exists():
            packed = np.load(directory / "cosine-i8.npy", mmap_mode="r"), np.load(scales)
        return cls(keys, rows, packed)

    def _candidates(self, start, count, query, k):
        from ._numba import PACKED_ROWS, packed_scores, winners

        if self.packed is None or k == count or not np.isfinite(query).all():
            return None

        codes, scales = self.packed
        first, offset = divmod(start, PACKED_ROWS)
        stop = (start + count + PACKED_ROWS - 1) // PACKED_ROWS
        scaled = query * scales
        estimates = packed_scores(codes[first:stop], scaled)[offset:offset + count]
        # A sample of distinct rows gives a lower bound. Balance the cost of
        # selecting from count / step rows with scoring about k * step originals.
        step = max(1, isqrt(count // (k * len(query))))
        sample = estimates[::step]
        kth = float(sample[winners(sample, k)[-1]])
        # Each coordinate rounds by at most half a scale step. Allow that error on
        # both sides of the cutoff, plus rounding in the two float dot products.
        margin = np.abs(scaled).sum(dtype=np.float64) + 8 * len(scaled) * np.finfo(np.float32).eps
        return np.flatnonzero(estimates >= np.float32(kth - margin))

    def _best(self, start, rows, queries, k):
        from ._numba import dot_rows, winners

        candidates = None
        if len(queries) == 1:
            candidates = self._candidates(start, len(rows), queries[0], k)
            scores = dot_rows(rows, queries[0], candidates)[None, :]
        else:
            scores = queries @ rows.T
        np.fmax(scores, -np.inf, out=scores)  # Undefined cosine ranks after every valid score.
        positions = np.stack([winners(row, k) for row in scores])
        values = np.take_along_axis(scores, positions, axis=1)
        return (positions if candidates is None else candidates[positions]), values

    def nearest(self, queries, k, budget):
        """Keep the best k per window. Space for scores depends on the number of queries."""
        queries = unit_rows(queries)
        best = np.empty((len(queries), 0), dtype=np.intp)
        values = np.empty(best.shape, dtype=np.float32)
        width = max(1, budget // (4 * len(queries) + 16))
        for start in range(0, len(self.rows), width):
            rows = self.rows[start:start + width]
            positions, local = self._best(start, rows, queries, min(k, len(rows)))
            if len(rows) == len(self.rows):
                return self.keys[positions]
            keys = np.concatenate((best, start + positions), axis=1)
            scores = np.concatenate((values, local), axis=1)
            order = np.lexsort((keys, -scores), axis=1)[:, :k]
            best = np.take_along_axis(keys, order, axis=1)
            values = np.take_along_axis(scores, order, axis=1)
        return self.keys[best]
