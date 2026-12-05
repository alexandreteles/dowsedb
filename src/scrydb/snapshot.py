"""Publish a self-contained, read-only generation of a ScryDB index."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import Index
from .search.precision import PRECISIONS
from .storage.migration import SNAPSHOT_ID
from .vector.matrix import MATRIX_CLASSES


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
            with Index.open(db) as frozen, frozen.conn:
                frozen.conn.execute("PRAGMA journal_mode=DELETE")
                for precision in PRECISIONS:
                    dim = frozen._dimension(f"vec_documents_{precision}")
                    if dim is not None:
                        MATRIX_CLASSES[precision].read(frozen.conn, dim, stage)
                frozen.conn.execute(f"PRAGMA application_id={SNAPSHOT_ID}")
            stage.rename(target)

    def __init__(self, db_path, vec_ext_path="auto"):
        self.db_path = Path(db_path).resolve()
        self._mapped: dict[str, object] = {}
        db = self.db_path / "index.sqlite"
        self.conn = sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            self._configure(vec_ext_path)
            if not self._is_snapshot():
                raise ValueError("Open a generation published by Snapshot.build()")
            self.conn.execute(f"PRAGMA mmap_size={db.stat().st_size}")
            self._open_vectors()
        except BaseException:
            self._mapped.clear()
            self.conn.close()
            raise

    def _open_vectors(self) -> None:
        for precision in PRECISIONS:
            dim = self._dimension(f"vec_documents_{precision}")
            if dim is not None:
                self._mapped[precision] = MATRIX_CLASSES[precision].open(self.db_path, dim)

    def _matrix(self, precision: str, dim: int):
        return self._mapped[precision]

    def close(self) -> None:
        self._mapped.clear()
        super().close()
