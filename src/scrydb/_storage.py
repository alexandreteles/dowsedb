"""SQLite layouts for writable vectors and their published copies."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib.resources import files
from pathlib import Path

import numpy as np

from ._matrix import FloatMatrix, workspace


def enable(conn, path):
    if path == "auto":
        path = files("sqlite_vector") / "binaries" / "vector"
    try:
        conn.enable_load_extension(True)
    except AttributeError as exc:
        raise RuntimeError("Use a Python build with SQLite enable_load_extension support, such as uv or Homebrew.") from exc
    try:
        conn.load_extension(str(path))
        conn.execute("SELECT vector_version()")
    except sqlite3.OperationalError as exc:
        raise RuntimeError(f"Cannot load sqlite-vector from {str(path)!r}: {exc}") from exc
    finally:
        conn.enable_load_extension(False)


def metadata(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS scry_vectors(name TEXT PRIMARY KEY, dim INTEGER NOT NULL)")


def init(conn, table, precision, dim):
    kind, metric = {"binary": ("1BIT", "HAMMING"), "int8": ("INT8", "COSINE"),
                    "float": ("FLOAT32", "COSINE")}[precision]
    conn.execute("SELECT vector_init(?, 'embedding', ?)", (table, f"type={kind},distance={metric},dimension={dim}"))


def encode(vector, precision):
    if precision == "binary":
        return np.packbits(vector > 0, bitorder="little").tobytes()
    if precision == "int8":
        from ._numba import quantize_int8
        return quantize_int8(vector).tobytes()
    return vector.tobytes()


def byte_size(precision, dim):
    return {"float": dim * 4, "int8": dim, "binary": (dim + 7) // 8}[precision]


def batch_dimension(rows):
    dim = rows[0][1].size
    for _, vector in rows:
        if vector.ndim != 1 or not 1 <= vector.size <= 8192 or not np.isfinite(vector).all():
            raise ValueError("Expected a finite, one-dimensional embedding with 1 to 8192 components")
        if vector.size != dim:
            raise sqlite3.OperationalError("Dimension mismatch within embedding batch")
    return dim


def create(conn, table, precision, dim):
    if not 1 <= dim <= 8192:
        raise ValueError(f"Unsupported embedding dimension {dim} in {table}")
    size = byte_size(precision, dim)
    conn.execute(f"CREATE TABLE {table}(rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL "
                 f"CHECK(typeof(embedding)='blob' AND length(embedding)={size}))")
    conn.execute("INSERT INTO scry_vectors VALUES(?,?)", (table, dim))
    if table == "vec_documents_float":
        _track_float_writes(conn, table)


def _track_float_writes(conn, table):
    conn.execute("CREATE TABLE scry_float_changes(seq INTEGER PRIMARY KEY, id INTEGER NOT NULL)")
    keep = max(1, workspace(conn) // 16)  # Two integers per journal entry.
    for event, ids in (("INSERT", "(new.rowid)"), ("DELETE", "(old.rowid)"),
                       ("UPDATE", "(old.rowid),(new.rowid)")):
        conn.execute(f"CREATE TRIGGER scry_float_{event} AFTER {event} ON {table} BEGIN "
                     f"INSERT INTO scry_float_changes(id) VALUES {ids}; "
                     f"DELETE FROM scry_float_changes WHERE seq <= last_insert_rowid() - {keep}; END")


_refreshes = ThreadPoolExecutor(max_workers=1)


def _read_committed(path, dim):
    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        version, = db.execute("SELECT max(seq) FROM scry_float_changes").fetchone()
        return version or 0, FloatMatrix.read(db, dim)


class LiveFloats:
    """Rescore changed row IDs against the current transaction, including replacements and deletions."""
    def __init__(self):
        self.matrix = None
        self.version = 0
        self.work = 0
        self.pending = None

    def candidates(self, conn, dim, queries, k):
        dirty = self._changes(conn, dim, len(queries))
        # At most len(dirty) old winners can have changed. The SQL join drops deleted records.
        keys = self.matrix.nearest(queries, k + len(dirty), workspace(conn))
        return [list(dict.fromkeys(row + dirty)) for row in keys.tolist()]

    def _changes(self, conn, dim, query_count):
        oldest, newest = conn.execute("SELECT (SELECT min(seq) FROM scry_float_changes), "
                                      "(SELECT max(seq) FROM scry_float_changes)").fetchone()
        newest = newest or 0
        self._accept_refresh(newest)
        if self.matrix is None or self.version < (oldest or 1) - 1:
            self.matrix = FloatMatrix.read(conn, dim)
            self.version, self.work = newest, 0
        if self.version == newest:
            return []
        rows = conn.execute("SELECT DISTINCT id FROM scry_float_changes WHERE seq>?", (self.version,))
        dirty = [rowid for rowid, in rows]
        self.work += len(dirty) * query_count
        if self.pending is None and self.work > len(self.matrix.keys):
            path = conn.execute("PRAGMA database_list").fetchone()[2]
            self.work = 0
            if path:
                self.pending = _refreshes.submit(_read_committed, path, dim)
            else:
                self.matrix = FloatMatrix.read(conn, dim)
                self.version = newest
                return []
        return dirty

    def _accept_refresh(self, newest):
        if self.pending is None or not self.pending.done():
            return
        if self.pending.exception() is None:
            version, matrix = self.pending.result()
            if version > newest:  # This read transaction still sees an older commit.
                return
            if version > self.version:
                self.matrix, self.version, self.work = matrix, version, 0
        self.pending = None

    def clear(self):
        if self.pending is not None and not self.pending.cancel():
            self.pending.exception()  # Release the worker's SQLite handle before the file can be removed.
        self.pending = self.matrix = None
