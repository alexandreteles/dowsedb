"""SQLite vector table helpers and per-connection live matrix caching."""
from __future__ import annotations

import sqlite3

import numpy as np

from ..vector.matrix import MATRIX_CLASSES


def metadata(conn) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS scry_vectors(name TEXT PRIMARY KEY, dim INTEGER NOT NULL)")


def vector_dimension(conn, table: str) -> "int | None":
    row = conn.execute("SELECT dim FROM scry_vectors WHERE name=?", (table,)).fetchone()
    return row[0] if row else None


def encode(vector: np.ndarray, precision: str) -> bytes:
    if precision == "binary":
        return np.packbits(vector > 0, bitorder="little").tobytes()
    if precision == "int4":
        from ..vector.int4 import quantize_int4

        return quantize_int4(vector).tobytes()
    if precision == "int8":
        from ..vector.kernels import quantize_int8

        return quantize_int8(vector).tobytes()
    if precision == "int16":
        from ..vector.kernels import quantize_int16

        return quantize_int16(vector).tobytes()
    return np.asarray(vector, dtype=np.float32).tobytes()


def byte_size(precision: str, dim: int) -> int:
    return {
        "float": dim * 4,
        "int16": dim * 2,
        "int8": dim,
        "int4": (dim + 1) // 2,
        "binary": (dim + 7) // 8,
    }[precision]


def batch_dimension(rows) -> int:
    dim = rows[0][1].size
    for _, vector in rows:
        if vector.ndim != 1 or not 1 <= vector.size <= 8192 or not np.isfinite(vector).all():
            raise ValueError("Expected a finite, one-dimensional embedding with 1 to 8192 components")
        if vector.size != dim:
            raise sqlite3.OperationalError("Dimension mismatch within embedding batch")
    return dim


def create(conn, table: str, precision: str, dim: int) -> None:
    if not 1 <= dim <= 8192:
        raise ValueError(f"Unsupported embedding dimension {dim} in {table}")
    size = byte_size(precision, dim)
    conn.execute(
        f"CREATE TABLE {table}(rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL "
        f"CHECK(typeof(embedding)='blob' AND length(embedding)={size}))"
    )
    conn.execute("INSERT INTO scry_vectors VALUES(?,?)", (table, dim))


def ensure_vector_table(conn, table: str, precision: str, dim: int) -> None:
    stored_dim = vector_dimension(conn, table)
    if stored_dim is None:
        create(conn, table, precision, dim)
    elif dim != stored_dim:
        raise sqlite3.OperationalError(f"Dimension mismatch: expected {stored_dim}, received {dim}")


class LiveCache:
    """In-memory vector matrices invalidated automatically on any local or external DB commit."""

    def __init__(self):
        self._entries: dict[str, tuple[tuple[int, int], object]] = {}
        self.ignored_changes = 0

    def _stamp(self, conn) -> tuple[int, int]:
        from .sqlite import connection_stamp

        data_version, changes = connection_stamp(conn)
        return data_version, changes - self.ignored_changes

    def get(self, conn, precision: str, dim: int):
        stamp = self._stamp(conn)
        cached = self._entries.get(precision)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        matrix = MATRIX_CLASSES[precision].read(conn, dim)
        self._entries[precision] = (stamp, matrix)
        return matrix

    def clear(self) -> None:
        self._entries.clear()
