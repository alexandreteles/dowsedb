"""Publish a self-contained, read-only generation of a ScryDB index."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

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


class Snapshot(Index):
    """Read-only index generation. Each reader maps the same published files."""

    @classmethod
    def build(cls, index: Index, directory) -> None:
        """Publish a read-only index to a new directory."""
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
            with closing(sqlite3.connect(db)) as destination:
                index.conn.backup(destination)
            # Build every derived table from the backup, even if the live writer moves on.
            with Index.open(db, vec_ext_path=index._vec_ext_path) as frozen:
                frozen.conn.execute("PRAGMA journal_mode=DELETE")
                with frozen.conn:
                    for precision in _PRECISIONS:
                        _copy_vectors(frozen, precision)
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
        except BaseException:
            self.conn.close()
            raise

    def _candidate_source(self, table, precision):
        return f"scry_snapshot_{precision} AS d", _CAST_EXPR[precision].replace("?", "d.embedding")
