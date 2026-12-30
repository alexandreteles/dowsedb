"""SQLite vector table helpers and batch embedding encoders.

This module manages the `dowse_vectors` dimension registry, creates checked
`vec_<collection>_<precision>` tables, validates input embedding matrices, and
encodes float32 vectors into `binary`, `int4`, `int8`, `int16`, or `float`
SQLite BLOBs.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


def metadata(conn: Any) -> None:
    """Create the `dowse_vectors` table if it does not exist.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
    """
    conn.execute(
        "CREATE TABLE IF NOT EXISTS dowse_vectors(name TEXT PRIMARY KEY, dim INTEGER NOT NULL)"
    )


def vector_dimension(conn: Any, table: str) -> int | None:
    """Return the registered component count for `table`, or `None` if absent.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
        table (str): Vector table name (for example `"vec_documents_int16"`).

    Returns:
        int | None: Stored vector dimension, or `None` when unregistered.
    """
    row = conn.execute("SELECT dim FROM dowse_vectors WHERE name=?", (table,)).fetchone()
    return row[0] if row else None


def encode_batch(matrix: np.ndarray, precision: str) -> list[bytes]:
    """Encode a validated 2-D float32 matrix into per-row SQLite BLOBs.

    Args:
        matrix (numpy.ndarray): Contiguous 2-D float32 array of shape
            `(N, dim)`.
        precision (str): Target canonical precision (`"binary"`, `"int4"`,
            `"int8"`, `"int16"`, or `"float"`).

    Returns:
        list[bytes]: List of `N` encoded BLOBs in row order.
    """
    if precision == "binary":
        encoded = np.packbits(matrix > 0, axis=1, bitorder="little")
    elif precision == "int4":
        from ..vector.int4 import quantize_int4_batch

        encoded = quantize_int4_batch(matrix)
    elif precision == "int8":
        from ..vector.kernels import quantize_int8_batch

        encoded = quantize_int8_batch(matrix)
    elif precision == "int16":
        from ..vector.kernels import quantize_int16_batch

        encoded = quantize_int16_batch(matrix)
    else:
        encoded = np.ascontiguousarray(matrix, dtype=np.float32)
    raw = memoryview(encoded).cast("B")
    stride = encoded.shape[1] * encoded.dtype.itemsize
    return [bytes(raw[offset : offset + stride]) for offset in range(0, len(raw), stride)]


def encode(vector: np.ndarray, precision: str) -> bytes:
    """Encode one 1-D vector into a SQLite BLOB for `precision`.

    Args:
        vector (numpy.ndarray): 1-D numeric vector.
        precision (str): Target canonical precision (`"binary"`, `"int4"`,
            `"int8"`, `"int16"`, or `"float"`).

    Returns:
        bytes: Encoded BLOB bytes.
    """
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
    """Return the exact SQLite BLOB byte length for `precision` and `dim`.

    Args:
        precision (str): Canonical vector precision name.
        dim (int): Vector component count.

    Returns:
        int: Required BLOB length in bytes.

    Raises:
        KeyError: If `precision` is not a recognized precision name.
    """
    return {
        "float": dim * 4,
        "int16": dim * 2,
        "int8": dim,
        "int4": (dim + 1) // 2,
        "binary": (dim + 7) // 8,
    }[precision]


def batch_matrix(rows: Sequence[tuple[str, np.ndarray]]) -> tuple[int, np.ndarray]:
    """Validate an embedding batch and pack it into one `(N, dim)` float32 array.

    Args:
        rows (Sequence[tuple[str, numpy.ndarray]]): Nonempty sequence of
            `(item_id, vector)` pairs.

    Returns:
        tuple[int, numpy.ndarray]: `(dim, matrix)` where `matrix` has dtype
            `float32` and shape `(len(rows), dim)`.

    Raises:
        ValueError: If any vector is not 1-D, has dimension outside `1..8192`,
            or contains non-finite values.
        sqlite3.OperationalError: If vectors in the batch have different
            dimensions.
    """
    dim = rows[0][1].size
    if not 1 <= dim <= 8192:
        raise ValueError("Expected a finite, one-dimensional embedding with 1 to 8192 components")
    matrix = np.empty((len(rows), dim), dtype=np.float32)
    for index, (_, vector) in enumerate(rows):
        if vector.ndim != 1 or not 1 <= vector.size <= 8192:
            raise ValueError(
                "Expected a finite, one-dimensional embedding with 1 to 8192 components"
            )
        if vector.size != dim:
            raise sqlite3.OperationalError("Dimension mismatch within embedding batch")
        matrix[index] = vector
    if not np.isfinite(matrix).all():
        raise ValueError("Expected a finite, one-dimensional embedding with 1 to 8192 components")
    return dim, matrix


def create(conn: Any, table: str, precision: str, dim: int) -> None:
    """Create a vector table with a BLOB length constraint and register `dim`.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
        table (str): Vector table name to create.
        precision (str): Canonical vector precision name.
        dim (int): Vector component count (`1..8192`).

    Raises:
        ValueError: If `dim` is outside `1..8192`.
        KeyError: If `precision` is not recognized.
    """
    if not 1 <= dim <= 8192:
        raise ValueError(f"Unsupported embedding dimension {dim} in {table}")
    size = byte_size(precision, dim)
    conn.execute(
        f"CREATE TABLE {table}(rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL "
        f"CHECK(typeof(embedding)='blob' AND length(embedding)={size}))"
    )
    conn.execute("INSERT INTO dowse_vectors VALUES(?,?)", (table, dim))


def ensure_vector_table(conn: Any, table: str, precision: str, dim: int) -> None:
    """Create `table` if absent, or check that its stored dimension matches `dim`.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
        table (str): Vector table name.
        precision (str): Canonical vector precision name.
        dim (int): Expected vector component count.

    Raises:
        ValueError: If `dim` is outside `1..8192` when creating the table.
        sqlite3.OperationalError: If `table` already exists with a different
            dimension.
    """
    stored_dim = vector_dimension(conn, table)
    if stored_dim is None:
        create(conn, table, precision, dim)
    elif dim != stored_dim:
        raise sqlite3.OperationalError(f"Dimension mismatch: expected {stored_dim}, received {dim}")
