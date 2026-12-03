"""Publish a self-contained, read-only generation of a ScryDB index."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _storage
from ._matrix import FloatMatrix, workspace
from .core import Index, _CAST_EXPR, _PRECISIONS, _SNAPSHOT_ID


def _copy_vectors(index, precision):
    source = f"vec_documents_{precision}"
    if index._table_exists(source):
        table = f"scry_snapshot_{precision}"
        index.conn.execute(f"CREATE TABLE {table}(id TEXT PRIMARY KEY, embedding BLOB NOT NULL)")
        index.conn.execute(
            f"INSERT INTO {table} SELECT d.id, v.embedding FROM {source} AS v "
            "CROSS JOIN documents AS d WHERE d.rowid=v.rowid"
        )


def _publish_vectors(index, stage):
    if not index._native:
        for precision in _PRECISIONS:
            _copy_vectors(index, precision)
        return
    dim = index._dimension("vec_documents_float")
    if dim is not None:
        FloatMatrix.read(index.conn, dim, stage)
    _copy_vectors(index, "binary")
    if index._table_exists("scry_snapshot_binary"):
        size = index.conn.execute("SELECT length(embedding) FROM scry_snapshot_binary LIMIT 1").fetchone()
        if size:
            dim = size[0] * 8
            _storage.init(index.conn, "scry_snapshot_binary", "binary", dim)
            index.conn.execute("SELECT vector_quantize('scry_snapshot_binary','embedding','qtype=1BIT')")
            index.conn.execute("INSERT INTO scry_vectors VALUES('scry_snapshot_binary',?)", (dim,))


class Snapshot(Index):
    """Read-only index generation. Each reader maps the same published files."""

    @classmethod
    def build(cls, index: Index, directory) -> None:
        """Publish a read-only index to a new directory."""
        target = Path(directory).absolute()
        if target.exists():
            raise FileExistsError(target)
        if index.conn.in_transaction:
            raise ValueError("Finish the current transaction before publishing a snapshot")
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "generation"
            stage.mkdir()
            db = stage / "index.sqlite"
            # Build every derived table from the backup, even if the live writer moves on.
            with index._backup(db, index._vec_ext_path) as frozen:
                if index._vec_ext_path == "auto" and not frozen._native:
                    frozen._upgrade_vectors()
                with frozen.conn:
                    _publish_vectors(frozen, stage)
                    frozen.conn.execute(f"PRAGMA application_id={_SNAPSHOT_ID}")
            stage.rename(target)

    def __init__(self, db_path, vec_ext_path="auto"):
        self.db_path = Path(db_path).resolve()
        db = self.db_path / "index.sqlite"
        self.conn = sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            self._configure(vec_ext_path)
            if not self._is_snapshot():
                raise ValueError("Open a generation published by Snapshot.build()")
            self.conn.execute(f"PRAGMA mmap_size={db.stat().st_size}")
            self._packed = super()._dimension("scry_snapshot_binary")
            if self._packed:
                _storage.init(self.conn, "scry_snapshot_binary", "binary", self._packed)
                self.conn.execute("SELECT vector_quantize_preload('scry_snapshot_binary','embedding')")
            if self._dimension("vec_documents_float") is not None:
                self._mapped = FloatMatrix.open(self.db_path)
        except BaseException:
            self.conn.close()
            raise

    def _float_keys(self, queries, dim, k):
        return self._mapped.nearest(queries, k, workspace(self.conn)).tolist()

    def _dimension(self, table):
        if table == "vec_documents_binary":
            return self._packed
        return super()._dimension(table)

    def _vector_scan(self, table, precision, dim, value, expr, limit):
        if precision == "binary":
            return self.conn.execute(
                f"SELECT d.id,v.distance FROM vector_quantize_scan('scry_snapshot_binary','embedding',{expr},?) v "
                "CROSS JOIN scry_snapshot_binary d ON d.rowid=v.rowid ORDER BY v.distance", (value, limit))
        return super()._vector_scan(table, precision, dim, value, expr, limit)

    def _candidate_source(self, table, precision):
        if self._native and precision != "binary":
            return super()._candidate_source(table, precision)
        return f"scry_snapshot_{precision} AS d", _CAST_EXPR[precision].replace("?", "d.embedding")

    def close(self):
        self._mapped = None
        super().close()
