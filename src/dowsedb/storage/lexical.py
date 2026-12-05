"""Tantivy-backed full-text (BM25) index synchronized with SQLite documents."""
from __future__ import annotations

import shutil
import weakref
from contextlib import contextmanager
from pathlib import Path

import tantivy

from ..vector.parallel import available_cores
from . import analyzers
from . import sqlite as sqlite_store

_VERSION_FILE = ".dowse_version"
_CONFIG_FILE = ".dowse_config"
_MIN_HEAP_PER_THREAD = 15_000_000
_BULK_HEAP_PER_THREAD = 32_000_000
_MAX_AUTO_THREADS = 8
_PENDING_FLUSH_DOCS = 4096

# Process-local registry so multiple Index handles on the same directory
# flush pending writes / hand off warm writers cleanly without LockBusy.
_LIVE_STORES: dict[Path, weakref.WeakSet["TantivyStore"]] = {}


def sidecar_path(db_path: "str | Path | None") -> "Path | None":
    """Return the on-disk Tantivy sidecar directory for *db_path*, or ``None`` for in-memory stores."""
    if db_path is None:
        return None
    raw = str(db_path)
    if not raw or raw == ":memory:" or raw.startswith("file::memory:"):
        return None
    return Path(f"{raw}.tantivy")


def _writer_config(doc_count: int, configured_threads: "int | None" = None, *, bulk: bool = False) -> tuple[int, int]:
    if configured_threads is not None:
        heap = _BULK_HEAP_PER_THREAD if (bulk or doc_count >= 256) else _MIN_HEAP_PER_THREAD
        return heap * configured_threads, configured_threads
    if not bulk and doc_count < 256:
        return _MIN_HEAP_PER_THREAD, 1
    max_threads = max(1, min(available_cores(), _MAX_AUTO_THREADS))
    threads = max_threads if bulk else max(1, min(max_threads, doc_count // 128))
    return _BULK_HEAP_PER_THREAD * threads, threads


def _write_docs(writer, deletes, docs, config: analyzers.LexicalConfig, custom_tokenizer=None) -> None:
    for doc_id in deletes:
        writer.delete_documents_by_term("id", doc_id)
    for doc_id, text, doc_lang in docs:
        writer.add_document(analyzers.build_document(doc_id, text, config, doc_lang=doc_lang, custom_tokenizer=custom_tokenizer))


def _abort_writer(writer) -> None:
    try:
        writer.rollback()
        writer.wait_merging_threads()
    except Exception:
        pass
    del writer


def _populate_from_sqlite(
    index: tantivy.Index, conn, decode_payload, config: analyzers.LexicalConfig, *,
    custom_tokenizer=None, threads: "int | None", clear_existing: bool, finalize: bool,
) -> None:
    doc_count, = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
    heap, num_threads = _writer_config(doc_count, threads)
    writer = index.writer(heap_size=heap, num_threads=num_threads)
    try:
        if clear_existing:
            writer.delete_all_documents()
        for doc_id, text, doc_lang in sqlite_store.iter_document_texts(conn, decode_payload):
            writer.add_document(analyzers.build_document(doc_id, text, config, doc_lang=doc_lang, custom_tokenizer=custom_tokenizer))
        writer.commit()
        if finalize:
            writer.garbage_collect_files()
            writer.wait_merging_threads()
    finally:
        del writer


class TantivyStore:
    """Manages a local or in-memory Tantivy index synchronized with SQLite ``documents``.

    Small document updates are buffered in Python after SQLite commits and flushed
    lazily on the next lexical read, explicit ``flush()``, ``close()``, or once the
    buffer reaches ``_PENDING_FLUSH_DOCS``. Reader reloads are also deferred until read.
    """

    def __init__(
        self, directory: "Path | None", *, config: "analyzers.LexicalConfig | None" = None,
        custom_tokenizer=None, readonly: bool = False, warm_writer: bool = False, threads: "int | None" = None,
    ):
        if threads is not None and (isinstance(threads, bool) or threads < 1):
            raise ValueError("lexical_threads must be a positive integer")
        self.config = config or analyzers.LexicalConfig()
        self._config_json = self.config.to_json()
        self.custom_tokenizer = custom_tokenizer
        self.schema = analyzers.build_schema(self.config)
        self._dir = None if directory is None else directory.resolve()
        self._readonly = readonly
        self._warm_writer_enabled = warm_writer
        self._warm_writer_depth = 0
        self._threads = threads
        self._index: "tantivy.Index | None" = None
        self._writer = None
        self._writer_threads = 0
        self._synced_version: "int | None" = None
        self._last_stamp: "tuple[int, int] | None" = None
        self._needs_reload = False

        # Deferred Tantivy updates already durably committed to SQLite.
        self._pending_base_version: "int | None" = None
        self._pending_target_version: "int | None" = None
        self._pending_deletes: set[str] = set()
        self._pending_docs: dict[str, tuple[str, "str | None"]] = {}
        self._pending_conn = None
        self._pending_decode = None

        if self._dir is None:
            self._index = analyzers.create_index(self.schema, self.config, self.custom_tokenizer)
            self._synced_version = 0
        elif readonly:
            self._index = analyzers.open_index(self._dir, self.config, self.custom_tokenizer)
            self.schema = self._index.schema
        else:
            _LIVE_STORES.setdefault(self._dir, weakref.WeakSet()).add(self)
            if self._dir.exists() and (self._dir / "meta.json").is_file() and self._disk_matches_config():
                self._index = analyzers.open_index(self._dir, self.config, self.custom_tokenizer)
                self._synced_version = self._read_disk_version()

    @classmethod
    def open_readonly(cls, directory: Path, *, config: "analyzers.LexicalConfig | None" = None, custom_tokenizer=None) -> "TantivyStore":
        return cls(directory, config=config, custom_tokenizer=custom_tokenizer, readonly=True)

    @classmethod
    def build_snapshot(
        cls, conn, decode_payload, directory: Path, *,
        config: "analyzers.LexicalConfig | None" = None, custom_tokenizer=None, threads: "int | None" = None,
    ) -> None:
        """Build a clean, merged Tantivy index at *directory* from *conn*'s documents table."""
        resolved_config = config or analyzers.LexicalConfig()
        directory.mkdir(parents=True, exist_ok=True)
        index = analyzers.create_index(analyzers.build_schema(resolved_config), resolved_config, custom_tokenizer, path=directory)
        _populate_from_sqlite(
            index, conn, decode_payload, resolved_config,
            custom_tokenizer=custom_tokenizer, threads=threads, clear_existing=False, finalize=True,
        )
        (directory / _CONFIG_FILE).write_text(resolved_config.to_json(), encoding="utf-8")

    @property
    def _keep_writer_alive(self) -> bool:
        return self._warm_writer_enabled or self._warm_writer_depth > 0

    def _clear_pending(self) -> None:
        self._pending_base_version = None
        self._pending_target_version = None
        self._pending_deletes.clear()
        self._pending_docs.clear()
        self._pending_conn = None
        self._pending_decode = None

    def _release_writer(self, *, wait_merges: bool = False) -> None:
        writer = self._writer
        self._writer = None
        self._writer_threads = 0
        if writer is not None:
            if wait_merges:
                writer.wait_merging_threads()
            del writer

    def _handoff_other_stores(self) -> None:
        if self._dir is None:
            return
        peers = _LIVE_STORES.get(self._dir)
        if not peers:
            return
        for peer in list(peers):
            if peer is self:
                continue
            if peer._pending_docs and peer._pending_conn is not None:
                peer.flush(peer._pending_conn, peer._pending_decode)
            peer._release_writer()

    def _read_disk_version(self) -> "int | None":
        if self._dir is None:
            return None
        path = self._dir / _VERSION_FILE
        if not path.is_file():
            return None
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except ValueError:
            return None

    def _disk_matches_config(self) -> bool:
        if self._dir is None:
            return True
        path = self._dir / _CONFIG_FILE
        return path.is_file() and path.read_text(encoding="utf-8").strip() == self._config_json

    def _write_disk_state(self, version: int) -> None:
        if self._dir is not None:
            (self._dir / _CONFIG_FILE).write_text(self._config_json, encoding="utf-8")
            (self._dir / _VERSION_FILE).write_text(str(version), encoding="utf-8")

    def _ensure_open(self) -> tantivy.Index:
        if self._index is not None:
            return self._index
        assert self._dir is not None
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index = analyzers.create_index(self.schema, self.config, self.custom_tokenizer, path=self._dir)
        return self._index

    def _open_for_rebuild(self) -> tuple[tantivy.Index, bool]:
        if self._dir is None:
            return analyzers.create_index(self.schema, self.config, self.custom_tokenizer), False
        # Rebuild in-place when the existing sidecar already matches our schema/config (avoids rmtree races).
        if (self._dir / "meta.json").is_file() and self._disk_matches_config():
            try:
                return analyzers.open_index(self._dir, self.config, self.custom_tokenizer), True
            except Exception:
                pass
        self._index = None
        if self._dir.exists():
            shutil.rmtree(self._dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        return analyzers.create_index(self.schema, self.config, self.custom_tokenizer, path=self._dir), False

    def _rebuild_from_sqlite(self, conn, decode_payload, target_version: int) -> None:
        self._handoff_other_stores()
        self._release_writer(wait_merges=True)
        self._clear_pending()
        index, existing_index = self._open_for_rebuild()
        _populate_from_sqlite(
            index, conn, decode_payload, self.config, custom_tokenizer=self.custom_tokenizer,
            threads=self._threads, clear_existing=existing_index, finalize=self._dir is not None,
        )
        self._index = index
        self._synced_version = target_version
        self._needs_reload = True
        self._write_disk_state(target_version)

    def _disk_aligned_at(self, version: int) -> bool:
        assert self._dir is not None
        return self._read_disk_version() == version and (self._dir / "meta.json").is_file() and self._disk_matches_config()

    def _prepare_incremental_index(self, base_version: int) -> "tantivy.Index | None":
        """Return an open index aligned at *base_version*, or ``None`` if a rebuild is required."""
        if self._dir is not None:
            if self._disk_aligned_at(base_version):
                index = self._ensure_open()
                self._synced_version = base_version
                return index
            if base_version == 0 and not (self._dir / "meta.json").is_file():
                index = self._ensure_open()
                self._synced_version = 0
                self._write_disk_state(0)
                return index
            return None
        if self._synced_version == base_version:
            assert self._index is not None
            return self._index
        return None

    def stage_batch(
        self, conn, decode_payload, existing_ids: "list[str]", text_batch: "list[tuple[str, str, str | None]]",
        prev_version: int, new_version: int, *, auto_flush: bool = True,
    ) -> None:
        """Buffer a committed SQLite document batch for deferred Tantivy commit."""
        if not text_batch:
            return
        if self._pending_base_version is None:
            self._pending_base_version = prev_version
        self._pending_target_version = new_version
        self._pending_deletes.update(existing_ids)
        for doc_id, text, doc_lang in text_batch:
            self._pending_docs[doc_id] = (text, doc_lang)
        self._pending_conn = conn
        self._pending_decode = decode_payload
        self._last_stamp = None
        if auto_flush and len(self._pending_docs) >= _PENDING_FLUSH_DOCS:
            self.flush(conn, decode_payload)

    def flush(self, conn, decode_payload) -> None:
        """Commit any buffered Tantivy writes in a single segment commit (without reloading)."""
        if self._readonly or not self._pending_docs:
            return
        self._handoff_other_stores()
        base_version = self._pending_base_version
        target_version = self._pending_target_version
        assert base_version is not None and target_version is not None
        deletes = list(self._pending_deletes)
        docs = [(doc_id, text, doc_lang) for doc_id, (text, doc_lang) in self._pending_docs.items()]
        self._clear_pending()

        if self._dir is not None and self._disk_aligned_at(target_version):
            self._ensure_open()
            self._synced_version = target_version
            self._needs_reload = True
            return
        index = self._prepare_incremental_index(base_version)
        if index is None:
            self._rebuild_from_sqlite(conn, decode_payload, sqlite_store.lexical_version(conn))
            return

        heap, num_threads = _writer_config(len(docs), self._threads)
        writer = self._writer
        if writer is None or (num_threads > self._writer_threads and len(docs) >= 256):
            self._release_writer()
            writer = index.writer(heap_size=heap, num_threads=num_threads)
            if self._keep_writer_alive:
                self._writer = writer
                self._writer_threads = num_threads
        try:
            _write_docs(writer, deletes, docs, self.config, self.custom_tokenizer)
            writer.commit()
        finally:
            if writer is not self._writer:
                del writer

        self._synced_version = target_version
        self._needs_reload = True
        self._write_disk_state(target_version)

    @contextmanager
    def bulk_session(self, conn, decode_payload):
        """Stream multiple committed SQLite batches into one parallel Tantivy writer and single commit."""
        writer = None
        target_version: "int | None" = None
        needs_rebuild = False

        def feed(existing_ids, text_batch, prev_version: int, new_version: int) -> None:
            nonlocal writer, target_version, needs_rebuild
            if not text_batch:
                return
            if needs_rebuild:
                target_version = new_version
                return
            if writer is None:
                self._handoff_other_stores()
                prior_deletes: list[str] = []
                prior_docs: list[tuple[str, str, "str | None"]] = []
                base_version = prev_version
                if self._pending_docs:
                    if self._pending_target_version == prev_version and self._pending_base_version is not None:
                        base_version = self._pending_base_version
                        prior_deletes = list(self._pending_deletes)
                        prior_docs = [(doc_id, text, lang) for doc_id, (text, lang) in self._pending_docs.items()]
                    self._clear_pending()
                index = self._prepare_incremental_index(base_version)
                if index is None:
                    needs_rebuild = True
                    target_version = new_version
                    return
                self._release_writer()
                heap, num_threads = _writer_config(len(text_batch), self._threads, bulk=True)
                writer = index.writer(heap_size=heap, num_threads=num_threads)
                _write_docs(writer, prior_deletes, prior_docs, self.config, self.custom_tokenizer)
            elif prev_version != target_version:
                _abort_writer(writer)
                writer = None
                needs_rebuild = True
                target_version = new_version
                return
            _write_docs(writer, existing_ids, text_batch, self.config, self.custom_tokenizer)
            target_version = new_version

        try:
            yield feed
        except BaseException:
            if writer is not None:
                _abort_writer(writer)
            raise
        if needs_rebuild:
            self._rebuild_from_sqlite(conn, decode_payload, sqlite_store.lexical_version(conn))
            self._last_stamp = None
        elif writer is not None and target_version is not None:
            try:
                writer.commit()
            finally:
                del writer
            self._synced_version = target_version
            self._needs_reload = True
            self._last_stamp = None
            self._write_disk_state(target_version)

    def commit_batches(self, conn, decode_payload, updates) -> None:
        """Commit queued ``Index.batch()`` lexical updates in one Tantivy commit."""
        if self._readonly or not updates:
            return
        total_docs = sum(len(text_batch) for _, text_batch, _, _ in updates)
        if total_docs >= 256:
            with self.bulk_session(conn, decode_payload) as feed:
                for existing_ids, text_batch, prev_version, new_version in updates:
                    feed(existing_ids, text_batch, prev_version, new_version)
            return
        for existing_ids, text_batch, prev_version, new_version in updates:
            self.stage_batch(conn, decode_payload, existing_ids, text_batch, prev_version, new_version, auto_flush=False)
        self.flush(conn, decode_payload)

    @contextmanager
    def warm_writer_session(self, conn, decode_payload):
        """Keep a reusable ``IndexWriter`` alive across commits for interleaved write/read loops."""
        if self._readonly:
            raise PermissionError("Cannot acquire a writer on a read-only snapshot")
        self._warm_writer_depth += 1
        try:
            yield
        finally:
            self._warm_writer_depth -= 1
            if self._warm_writer_depth == 0:
                if self._pending_docs:
                    self.flush(conn, decode_payload)
                if not self._warm_writer_enabled:
                    self._release_writer()

    def ensure_synced(self, conn, decode_payload) -> tantivy.Index:
        """Guarantee Tantivy matches committed SQLite ``documents`` and reload reader lazily."""
        if self._readonly:
            assert self._index is not None
            return self._index
        self._handoff_other_stores()
        if self._pending_docs:
            self.flush(conn, decode_payload)
        stamp = sqlite_store.connection_stamp(conn)
        if self._index is not None and self._last_stamp == stamp:
            if self._needs_reload:
                self._index.reload()
                self._needs_reload = False
            return self._index
        db_version = sqlite_store.lexical_version(conn)
        if self._dir is not None:
            if self._disk_aligned_at(db_version):
                index = self._ensure_open()
                if self._synced_version != db_version or self._needs_reload:
                    index.reload()
                    self._synced_version = db_version
                    self._needs_reload = False
                self._last_stamp = stamp
                return index
            if db_version == 0 and self._index is None and not (self._dir / "meta.json").is_file():
                index = self._ensure_open()
                self._synced_version = 0
                self._write_disk_state(0)
                self._needs_reload = False
                self._last_stamp = stamp
                return index
            self._rebuild_from_sqlite(conn, decode_payload, db_version)
        elif self._synced_version != db_version:
            self._rebuild_from_sqlite(conn, decode_payload, db_version)
        assert self._index is not None
        if self._needs_reload:
            self._index.reload()
            self._needs_reload = False
        self._last_stamp = stamp
        return self._index

    def invalidate(self) -> None:
        """Force the next read to re-check SQLite's lexical version (e.g. after replica sync)."""
        self._last_stamp = None
        self._needs_reload = True

    def optimize(self, conn, decode_payload) -> None:
        """Flush pending writes, wait for segment merges, and remove obsolete segment files."""
        index = self.ensure_synced(conn, decode_payload)
        self._release_writer()
        writer = index.writer(heap_size=_MIN_HEAP_PER_THREAD, num_threads=1)
        try:
            writer.garbage_collect_files()
            writer.wait_merging_threads()
        finally:
            del writer
        self._needs_reload = True
        self._last_stamp = sqlite_store.connection_stamp(conn)

    def close(self, conn=None, decode_payload=None) -> None:
        if not self._readonly and self._pending_docs and conn is not None:
            try:
                self.flush(conn, decode_payload)
            except BaseException:
                self._clear_pending()
                raise
        self._release_writer()
        self._index = None
        self._last_stamp = None
        if self._dir is not None:
            peers = _LIVE_STORES.get(self._dir)
            if peers is not None:
                peers.discard(self)
