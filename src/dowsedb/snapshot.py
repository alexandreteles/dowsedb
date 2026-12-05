"""Publish a self-contained, read-only generation of a dowsedb index."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import Index
from .search.precision import PRECISIONS
from .storage import analyzers as lexical_analyzers
from .storage import lexical as lexical_store
from .storage import sqlite as sqlite_store
from .storage import vectors as vector_storage
from .storage.sqlite import SNAPSHOT_ID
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
            sqlite_store.backup_database(index.conn, db)
            with closing(sqlite_store.connect(db)) as frozen, frozen:
                frozen.execute("PRAGMA journal_mode=DELETE")
                for precision in PRECISIONS:
                    dim = vector_storage.vector_dimension(frozen, f"vec_documents_{precision}")
                    if dim is not None:
                        MATRIX_CLASSES[precision].read(frozen, dim, stage)
                lexical_store.TantivyStore.build_snapshot(
                    frozen,
                    index._decode_payload,
                    stage / "tantivy",
                    config=index._lexical.config,
                    custom_tokenizer=index._lexical.custom_tokenizer,
                    threads=index._lexical._threads,
                )
                frozen.execute(f"PRAGMA application_id={SNAPSHOT_ID}")
            stage.rename(target)

    def __init__(
        self,
        db_path: "str | Path",
        *,
        backend: str = "sqlite",
        language: "str | None" = None,
        languages=None,
        tokenizer=None,
        **_ignored,
    ):
        if db_path is None:
            raise TypeError("Snapshot.open() requires a directory path")
        self.db_path = Path(db_path).resolve()
        self._mapped: dict[str, object] = {}
        self._owns_conn = True
        db = self.db_path / "index.sqlite"
        connect_kwargs = {k: v for k, v in _ignored.items() if k not in ("wal", "warm_writer", "lexical_threads")}
        self.conn = sqlite_store.connect(db, backend=backend, readonly=True, **connect_kwargs)
        self._lexical = None
        try:
            self._configure()
            if not self._is_snapshot():
                raise ValueError("Open a generation published by Snapshot.build()")
            self.conn.execute(f"PRAGMA mmap_size={db.stat().st_size}")
            self._open_vectors()
            lexical_cfg, custom_tok = lexical_analyzers.resolve_lexical_config(
                self.conn, language=language, languages=languages, tokenizer=tokenizer, readonly=True
            )
            self._lexical = lexical_store.TantivyStore.open_readonly(
                self.db_path / "tantivy", config=lexical_cfg, custom_tokenizer=custom_tok
            )
        except BaseException:
            self._mapped.clear()
            if self._lexical is not None:
                self._lexical.close()
            self.conn.close()
            raise

    @staticmethod
    def _reject_write() -> None:
        # Fail fast and consistently across sqlite3 and libsql (libsql raises ValueError on RO writes).
        raise sqlite3.OperationalError("attempt to write a readonly database")

    def index_documents(self, *args, **kwargs) -> None:
        self._reject_write()

    def index_queries(self, *args, **kwargs) -> None:
        self._reject_write()

    def optimize_fts(self) -> None:
        self._reject_write()

    def update_metadata(self, *args, **kwargs) -> None:
        self._reject_write()

    def batch(self):
        self._reject_write()

    def warm_writer(self):
        self._reject_write()

    def flush(self) -> None:
        self._reject_write()

    def sync(self) -> None:
        raise NotImplementedError("Snapshots are read-only generations and cannot be synced")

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
