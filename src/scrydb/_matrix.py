"""Exhaustive cosine search over immutable unit vectors."""
from __future__ import annotations

from functools import lru_cache
from tempfile import TemporaryFile

import numpy as np


def workspace(conn):
    pages, = conn.execute("PRAGMA cache_size").fetchone()
    if pages < 0:
        return -pages * 1024
    return max(1, pages) * conn.execute("PRAGMA page_size").fetchone()[0]


def unit_rows(rows):
    lengths = np.linalg.norm(rows.astype(np.float64), axis=1, keepdims=True)
    return (rows / lengths).astype(np.float32)


def _select(scores, k):
    # At the cutoff, prefer the first row in the matrix (ascending SQLite rowid).
    cutoff = np.partition(scores, len(scores) - k)[-k]
    better = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[:k - len(better)]
    positions = np.concatenate((better, tied))
    return positions[np.lexsort((positions, -scores[positions]))]


@lru_cache(maxsize=1)
def _kernels():
    try:
        from ._numba import dot_rows, winners
    except ImportError:
        return None, _select
    return dot_rows, winners


class FloatMatrix:
    def __init__(self, keys, rows):
        self.keys = keys
        self.rows = rows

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
        return cls(keys, rows)

    @classmethod
    def open(cls, directory):
        return cls(*(np.load(directory / name, mmap_mode="r") for name in ("rowids.npy", "cosine.npy")))

    def nearest(self, queries, k, budget):
        """Keep the best k per window. Space for scores depends on the number of queries."""
        queries = unit_rows(queries)
        best = np.empty((len(queries), 0), dtype=np.intp)
        values = np.empty(best.shape, dtype=np.float32)
        dot, select = _kernels()
        width = max(1, budget // (4 * len(queries) + 16))
        for start in range(0, len(self.rows), width):
            rows = self.rows[start:start + width]
            if dot is not None and len(queries) == 1:
                scores = dot(rows, queries[0])[None, :]
            else:
                scores = queries @ rows.T
            positions = np.stack([select(row, min(k, len(row))) for row in scores])
            local = np.take_along_axis(scores, positions, axis=1)
            if len(rows) == len(self.rows):
                return self.keys[positions]
            keys = np.concatenate((best, start + positions), axis=1)
            scores = np.concatenate((values, local), axis=1)
            order = np.lexsort((keys, -scores), axis=1)[:, :k]
            best = np.take_along_axis(keys, order, axis=1)
            values = np.take_along_axis(scores, order, axis=1)
        return self.keys[best]
