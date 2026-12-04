"""Publish a self-contained, read-only generation of a ScryDB index."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _storage
from ._matrix import FloatMatrix, workspace
from ._migration import SNAPSHOT_ID
from .core import Index


class Snapshot(Index):
    """Read-only index generation. Each reader maps the same published files."""

    @classmethod
    def build(cls, index: Index, directory) -> None:
        """Publish all search data from one committed backup."""
        if isinstance(index, Snapshot):
            raise ValueError("Build snapshots from a writable Index, not an existing Snapshot")
        target = Path(directory).absolute()
        if target.exists():
            raise FileExistsError(target)
        if index.conn.in_transaction:
            raise ValueError("Finish the current transaction before publishing a snapshot")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "generation"
            stage.mkdir()
            db = stage / "index.sqlite"
            with closing(sqlite3.connect(db)) as copy:
                index.conn.backup(copy)
            with Index.open(db, vec_ext_path=index._vec_ext_path) as frozen, frozen.conn:
                frozen.conn.execute("PRAGMA journal_mode=DELETE")
                dim = frozen._dimension("vec_documents_float")
                if dim is not None:
                    FloatMatrix.read(frozen.conn, dim, stage)
                binary = frozen._dimension("vec_documents_binary")
                if binary is not None and frozen.conn.execute("SELECT 1 FROM vec_documents_binary LIMIT 1").fetchone():
                    if index._vec_ext_path is None:
                        _storage.enable(frozen.conn, "auto")
                    _storage.init(frozen.conn, "vec_documents_binary", "binary", binary)
                    frozen.conn.execute("SELECT vector_quantize('vec_documents_binary','embedding','qtype=1BIT')")
                frozen.conn.execute(f"PRAGMA application_id={SNAPSHOT_ID}")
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
            if vec_ext_path is not None:
                self._open_vectors()
        except BaseException:
            self.conn.close()
            raise

    def _open_vectors(self):
        if self._dimension("vec_documents_float") is not None:
            self._mapped = FloatMatrix.open(self.db_path)
        dim = self._dimension("vec_documents_binary")
        if dim is not None and self.conn.execute("SELECT 1 FROM vec_documents_binary LIMIT 1").fetchone():
            _storage.init(self.conn, "vec_documents_binary", "binary", dim)
            self.conn.execute("SELECT vector_quantize_preload('vec_documents_binary','embedding')")
            self._binary_scan = "vector_quantize_scan"

    def _float_keys(self, queries, dim, k):
        return self._mapped.nearest(queries, k, workspace(self.conn)).tolist()

    def close(self):
        self._mapped = None
        super().close()
