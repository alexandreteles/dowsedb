"""Tantivy full-text (BM25) index synchronized with SQLite documents.

This module implements `TantivyStore`, which serializes Tantivy writers per
directory, buffers small committed writes until flush or read, streams bulk
batches into one writer, and builds ephemeral in-memory snapshots for
uncommitted transactions and outdated read-only connections.
"""

from __future__ import annotations

import os
import shutil
import threading
import uuid
import weakref
from contextlib import contextmanager, nullcontext, suppress
from typing import TYPE_CHECKING, Any

from ..vector.parallel import available_cores
from . import analyzers
from . import sqlite as sqlite_store

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    import tantivy

_VERSION_FILE = ".dowse_version"
_CONFIG_FILE = ".dowse_config"
_INDEX_ID_FILE = ".dowse_id"
_MIN_HEAP_PER_THREAD = 15_000_000
_BULK_HEAP_PER_THREAD = 32_000_000
_MAX_AUTO_THREADS = 8
_PENDING_FLUSH_DOCS = 4096

# Process-local registry and per-directory locks so multiple writable Index handles on the
# same directory serialize writer access and hand off warm writers cleanly without LockBusy.
_STORE_LOCK = threading.Lock()
_LIVE_STORES: dict[Path, weakref.WeakSet[TantivyStore]] = {}
_DIR_LOCKS: dict[Path, threading.RLock] = {}


def _dir_lock(directory: Path | None):
    if directory is None:
        return nullcontext()
    with _STORE_LOCK:
        lock = _DIR_LOCKS.get(directory)
        if lock is None:
            lock = threading.RLock()
            _DIR_LOCKS[directory] = lock
        return lock


def _writer_config(
    doc_count: int, configured_threads: int | None = None, *, bulk: bool = False
) -> tuple[int, int]:
    if configured_threads is not None:
        heap = _BULK_HEAP_PER_THREAD if (bulk or doc_count >= 256) else _MIN_HEAP_PER_THREAD
        return heap * configured_threads, configured_threads
    if not bulk and doc_count < 256:
        return _MIN_HEAP_PER_THREAD, 1
    max_threads = max(1, min(available_cores(), _MAX_AUTO_THREADS))
    threads = max_threads if bulk else max(1, min(max_threads, doc_count // 128))
    return _BULK_HEAP_PER_THREAD * threads, threads


def _write_docs(
    writer, deletes, docs, config: analyzers.LexicalConfig, custom_tokenizer=None
) -> None:
    for doc_id in deletes:
        writer.delete_documents_by_term("id", doc_id)
    for doc_id, text, doc_lang in docs:
        writer.add_document(
            analyzers.build_document(
                doc_id, text, config, doc_lang=doc_lang, custom_tokenizer=custom_tokenizer
            )
        )


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except BaseException:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _abort_writer(writer) -> None:
    with suppress(Exception):
        writer.rollback()
        writer.wait_merging_threads()
    del writer


def _populate_from_sqlite(
    index: tantivy.Index,
    conn,
    decode_payload,
    config: analyzers.LexicalConfig,
    *,
    custom_tokenizer=None,
    threads: int | None,
    clear_existing: bool,
    finalize: bool,
) -> None:
    (doc_count,) = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
    heap, num_threads = _writer_config(doc_count, threads)
    writer = index.writer(heap_size=heap, num_threads=num_threads)
    try:
        if clear_existing:
            writer.delete_all_documents()
        for doc_id, text, doc_lang in sqlite_store.iter_document_texts(conn, decode_payload):
            writer.add_document(
                analyzers.build_document(
                    doc_id, text, config, doc_lang=doc_lang, custom_tokenizer=custom_tokenizer
                )
            )
        writer.commit()
        if finalize:
            writer.garbage_collect_files()
            writer.wait_merging_threads()
    finally:
        del writer


class TantivyStore:
    """Local or in-memory Tantivy index synchronized with SQLite `documents`.

    Small document updates are buffered after SQLite commits and flushed lazily
    on the next lexical read, `flush()`, `close()`, or once the buffer reaches
    4,096 pending documents. Reader reloads are also deferred until read.

    Attributes:
        config (LexicalConfig): Active lexical analyzer configuration.
        custom_tokenizer (Any): Custom `tantivy.TextAnalyzer` or Python
            callable when `config.mode == "custom"`.
        schema (tantivy.Schema): Tantivy schema built from `config`.
    """

    def __init__(
        self,
        directory: Path | None,
        *,
        config: analyzers.LexicalConfig | None = None,
        custom_tokenizer: Any = None,
        readonly: bool = False,
        warm_writer: bool = False,
        threads: int | None = None,
        index_id: str = "",
    ) -> None:
        """Initialize a Tantivy store for a sidecar directory or memory.

        Args:
            directory (Path | None): Sidecar `tantivy/` directory, or `None`
                for an in-memory index.
            config (LexicalConfig | None): Lexical configuration (defaults to
                multilingual).
            custom_tokenizer (Any): Custom analyzer or Python callable when
                `config.mode == "custom"`.
            readonly (bool): Prevent disk mutations and fall back to memory
                when the on-disk sidecar is missing or stale.
            warm_writer (bool): Keep a reusable `IndexWriter` open across
                commits.
            threads (int | None): Positive Tantivy indexing thread override.
            index_id (str): Database `index_id` stored in `dowse_meta`.

        Raises:
            ValueError: If `threads` is a `bool` or less than 1, or if a
                required custom `tantivy.TextAnalyzer` is missing.
        """
        if threads is not None and (isinstance(threads, bool) or threads < 1):
            raise ValueError("lexical_threads must be a positive integer")
        self.config = config or analyzers.LexicalConfig()
        self._config_json = self.config.to_json()
        self.custom_tokenizer = custom_tokenizer
        self.schema = analyzers.build_schema(self.config)
        self._dir = None if directory is None else directory.resolve()
        self._lock = None if self._dir is None else _dir_lock(self._dir)
        self._readonly = readonly
        self._warm_writer_enabled = warm_writer
        self._warm_writer_depth = 0
        self._threads = threads
        self._index_id = index_id
        self._synced_id = index_id
        self._index: tantivy.Index | None = None
        self._index_on_disk = False
        self._writer = None
        self._writer_threads = 0
        self._synced_version: int | None = None
        self._last_stamp: tuple[int, int] | None = None
        self._needs_reload = False
        self._uncommitted_read_depth = 0
        self._uncommitted_snapshot: tantivy.Index | None = None
        self._flushing = False

        self._pending_deletes: set[str] = set()
        self._pending_docs: dict[str, tuple[str, str | None]] = {}
        self._clear_pending()

        if self._dir is None:
            self._index = analyzers.create_index(self.schema, self.config, self.custom_tokenizer)
            self._synced_version = 0
        else:
            if not readonly:
                with _STORE_LOCK:
                    _LIVE_STORES.setdefault(self._dir, weakref.WeakSet()).add(self)
            if self._disk_meta_ready(self._index_id):
                self._index = analyzers.open_index(self._dir, self.config, self.custom_tokenizer)
                self._index_on_disk = True
                self._synced_version = self._read_disk_version()

    @property
    def _keep_writer_alive(self) -> bool:
        return self._warm_writer_enabled or self._warm_writer_depth > 0

    def _clear_pending(self) -> None:
        self._pending_base_version: int | None = None
        self._pending_target_version: int | None = None
        self._pending_needs_rebuild = False
        self._pending_deletes.clear()
        self._pending_docs.clear()
        self._pending_conn = None
        self._pending_decode = None
        self._pending_thread_id: int | None = None

    def _drain_pending(self):
        deletes = list(self._pending_deletes)
        docs = [(doc_id, text, lang) for doc_id, (text, lang) in self._pending_docs.items()]
        base_ver, target_ver = self._pending_base_version, self._pending_target_version
        needs_rebuild = self._pending_needs_rebuild
        self._clear_pending()
        return base_ver, target_ver, deletes, docs, needs_rebuild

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
        with _STORE_LOCK:
            peers = list(_LIVE_STORES.get(self._dir) or ())
        current_tid = threading.get_ident()
        for peer in peers:
            if peer is self or peer._flushing:
                continue
            if (
                (peer._pending_docs or peer._pending_needs_rebuild)
                and peer._pending_conn is not None
                and peer._pending_thread_id == current_tid
            ):
                in_tx = sqlite_store.conn_in_transaction(peer._pending_conn)
                if in_tx is None:
                    peer._clear_pending()
                elif not in_tx:
                    try:
                        peer.flush(peer._pending_conn, peer._pending_decode)
                    except BaseException as exc:
                        if sqlite_store.is_closed_connection_error(exc):
                            peer._clear_pending()
                        else:
                            raise
            peer._release_writer()

    def _read_disk_text(self, filename: str) -> str | None:
        if self._dir is None:
            return None
        path = self._dir / filename
        return path.read_text(encoding="utf-8").strip() if path.is_file() else None

    def _read_disk_version(self) -> int | None:
        raw = self._read_disk_text(_VERSION_FILE)
        if raw is None:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    def _read_disk_id(self) -> str:
        return self._read_disk_text(_INDEX_ID_FILE) or ""

    def _disk_matches_config(self) -> bool:
        return self._dir is None or self._read_disk_text(_CONFIG_FILE) == self._config_json

    def _write_disk_state(self, version: int, index_id: str) -> None:
        if self._dir is not None:
            _atomic_write_text(self._dir / _CONFIG_FILE, self._config_json)
            _atomic_write_text(self._dir / _INDEX_ID_FILE, index_id)
            _atomic_write_text(self._dir / _VERSION_FILE, str(version))

    def _mark_synced(
        self,
        version: int,
        db_id: str,
        stamp: tuple[int, int] | None,
        *,
        reload_needed: bool = False,
    ) -> None:
        self._synced_version = version
        self._synced_id = db_id
        self._needs_reload = reload_needed
        self._last_stamp = stamp

    def _ensure_open(self, db_id: str | None = None) -> tantivy.Index:
        if self._index is not None and (db_id is None or self._synced_id == db_id):
            return self._index
        assert self._dir is not None
        self._release_writer()
        self._dir.mkdir(parents=True, exist_ok=True)
        if (self._dir / "meta.json").is_file() and self._disk_matches_config():
            self._index = analyzers.open_index(self._dir, self.config, self.custom_tokenizer)
        else:
            self._index = analyzers.create_index(
                self.schema, self.config, self.custom_tokenizer, path=self._dir
            )
        self._index_on_disk = True
        return self._index

    def _open_for_rebuild(self) -> tuple[tantivy.Index, bool]:
        if self._dir is None:
            return analyzers.create_index(self.schema, self.config, self.custom_tokenizer), False
        # Rebuild in-place when the existing sidecar already matches our schema/config (avoids rmtree races).
        if (self._dir / "meta.json").is_file() and self._disk_matches_config():
            with suppress(Exception):
                return analyzers.open_index(self._dir, self.config, self.custom_tokenizer), True
        self._index = None
        if self._dir.exists():
            shutil.rmtree(self._dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        return analyzers.create_index(
            self.schema, self.config, self.custom_tokenizer, path=self._dir
        ), False

    def _rebuild_from_sqlite(self, conn, decode_payload, target_version: int, db_id: str) -> None:
        with self._lock or nullcontext():
            self._handoff_other_stores()
            self._release_writer(wait_merges=True)
            self._clear_pending()
            index, existing_index = self._open_for_rebuild()
            _populate_from_sqlite(
                index,
                conn,
                decode_payload,
                self.config,
                custom_tokenizer=self.custom_tokenizer,
                threads=self._threads,
                clear_existing=existing_index,
                finalize=self._dir is not None,
            )
            self._index = index
            self._index_on_disk = self._dir is not None
            self._index_id = db_id
            self._mark_synced(target_version, db_id, None, reload_needed=True)
            self._write_disk_state(target_version, db_id)

    def _disk_meta_ready(self, index_id: str) -> bool:
        return (
            self._dir is not None
            and (self._dir / "meta.json").is_file()
            and self._disk_matches_config()
            and self._read_disk_id() == index_id
        )

    def _disk_aligned_at(self, version: int, index_id: str) -> bool:
        return self._read_disk_version() == version and self._disk_meta_ready(index_id)

    def _prepare_incremental_index(self, base_version: int, db_id: str) -> tantivy.Index | None:
        """Return an open index aligned at *(base_version, db_id)*, or ``None`` if a rebuild is required."""
        if self._dir is None:
            return self._index if self._synced_version == base_version else None
        if self._disk_aligned_at(base_version, db_id):
            index = self._ensure_open(db_id)
            self._synced_version, self._synced_id = base_version, db_id
            return index
        if base_version == 0 and not (self._dir / "meta.json").is_file():
            index = self._ensure_open(db_id)
            self._synced_version, self._synced_id = 0, db_id
            self._write_disk_state(0, db_id)
            return index
        return None

    def stage_batch(
        self,
        conn: Any,
        decode_payload: Callable[[Any], Any],
        existing_ids: list[str],
        text_batch: list[tuple[str, str, str | None]],
        prev_version: int,
        new_version: int,
        *,
        auto_flush: bool = True,
    ) -> None:
        """Buffer a committed SQLite document batch for deferred Tantivy commit.

        Marks the store for a full rebuild if a version gap is detected.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            decode_payload (Callable[[Any], Any]): JSON payload decoder.
            existing_ids (list[str]): Previously indexed IDs to delete before
                re-adding.
            text_batch (list[tuple[str, str, str | None]]): `(doc_id, text,
                doc_lang)` tuples written in the SQLite batch.
            prev_version (int): Expected `lexical_version` before the batch.
            new_version (int): Resulting `lexical_version` after the batch.
            auto_flush (bool): Flush immediately when the buffer reaches the
                4,096-document threshold.
        """
        if not text_batch:
            return
        if self._pending_needs_rebuild or (
            self._pending_target_version is not None
            and prev_version != self._pending_target_version
        ):
            # A version gap (e.g., an intervening external transaction or another process)
            # means buffered deltas are incomplete; defer to a full rebuild from SQLite.
            self._clear_pending()
            self._pending_needs_rebuild = True
            self._pending_conn = conn
            self._pending_decode = decode_payload
            self._pending_thread_id = threading.get_ident()
            self._last_stamp = None
            self._needs_reload = True
            return
        if self._pending_base_version is None:
            self._pending_base_version = prev_version
        self._pending_target_version = new_version
        self._pending_deletes.update(existing_ids)
        for doc_id, text, doc_lang in text_batch:
            self._pending_docs[doc_id] = (text, doc_lang)
        self._pending_conn = conn
        self._pending_decode = decode_payload
        self._pending_thread_id = threading.get_ident()
        self._last_stamp = None
        if auto_flush and len(self._pending_docs) >= _PENDING_FLUSH_DOCS:
            self.flush(conn, decode_payload)

    def flush(
        self, conn: Any, decode_payload: Callable[[Any], Any], *, sync_if_behind: bool = False
    ) -> None:
        """Commit buffered Tantivy writes in one segment commit.

        Rebuilds from SQLite when buffered deltas do not align with the
        on-disk sidecar version or when `sync_if_behind=True` detects drift.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            decode_payload (Callable[[Any], Any]): JSON payload decoder.
            sync_if_behind (bool): Rebuild when the sidecar lags behind SQLite
                even if no pending Python buffer exists.
        """
        if self._readonly or self._flushing:
            return
        if not self._pending_docs and not self._pending_needs_rebuild and not sync_if_behind:
            return
        with self._lock or nullcontext():
            if self._flushing:
                return
            self._flushing = True
            try:
                # Drain before handing off to peer stores so mutual flushes never recurse.
                base_version, target_version, deletes, docs, needs_rebuild = self._drain_pending()
                self._handoff_other_stores()
                db_version, db_id = sqlite_store.lexical_version(conn), sqlite_store.index_id(conn)
                if needs_rebuild:
                    self._rebuild_from_sqlite(conn, decode_payload, db_version, db_id)
                    return
                if not docs:
                    if self._dir is not None:
                        if self._disk_aligned_at(db_version, db_id):
                            return
                        if (
                            db_version == 0
                            and self._index is None
                            and not (self._dir / "meta.json").is_file()
                        ):
                            return
                    elif self._synced_version == db_version and self._synced_id == db_id:
                        return
                    self._rebuild_from_sqlite(conn, decode_payload, db_version, db_id)
                    return
                assert base_version is not None
                assert target_version is not None
                if (
                    self._dir is not None
                    and db_version >= target_version
                    and self._disk_aligned_at(db_version, db_id)
                ):
                    self._ensure_open(db_id)
                    self._mark_synced(db_version, db_id, self._last_stamp, reload_needed=True)
                    return
                index = self._prepare_incremental_index(base_version, db_id)
                if index is None:
                    self._rebuild_from_sqlite(conn, decode_payload, db_version, db_id)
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
                except BaseException:
                    if writer is self._writer:
                        self._writer = None
                        self._writer_threads = 0
                    _abort_writer(writer)
                    self._last_stamp = None
                    raise
                finally:
                    if writer is not self._writer:
                        del writer

                self._mark_synced(target_version, db_id, self._last_stamp, reload_needed=True)
                self._write_disk_state(target_version, db_id)
            finally:
                self._flushing = False

    @contextmanager
    def bulk_session(
        self, conn: Any, decode_payload: Callable[[Any], Any]
    ) -> Iterator[Callable[[list[str], list[tuple[str, str, str | None]], int, int], None]]:
        """Stream multiple committed SQLite batches into one parallel Tantivy commit.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            decode_payload (Callable[[Any], Any]): JSON payload decoder.

        Yields:
            Callable[[list[str], list[tuple[str, str, str | None]], int, int], None]:
                Callback accepting `(existing_ids, text_batch, prev_version,
                new_version)` for each committed batch.
        """
        writer, target_version, needs_rebuild, lock_held = None, None, False, False
        db_id = sqlite_store.index_id(conn)

        def feed(existing_ids, text_batch, prev_version: int, new_version: int) -> None:
            nonlocal writer, target_version, needs_rebuild, lock_held
            if not text_batch:
                return
            if needs_rebuild:
                target_version = new_version
                return
            if writer is None:
                if not lock_held and self._lock is not None:
                    self._lock.acquire()
                    lock_held = True
                self._handoff_other_stores()
                prior_deletes, prior_docs, base_version = [], [], prev_version
                if self._pending_docs or self._pending_needs_rebuild:
                    p_base, p_target, p_del, p_docs, p_rebuild = self._drain_pending()
                    if p_rebuild:
                        needs_rebuild, target_version = True, new_version
                        return
                    if p_target == prev_version and p_base is not None:
                        base_version, prior_deletes, prior_docs = p_base, p_del, p_docs
                index = self._prepare_incremental_index(base_version, db_id)
                if index is None:
                    needs_rebuild, target_version = True, new_version
                    return
                self._release_writer()
                heap, num_threads = _writer_config(len(text_batch), self._threads, bulk=True)
                writer = index.writer(heap_size=heap, num_threads=num_threads)
                _write_docs(writer, prior_deletes, prior_docs, self.config, self.custom_tokenizer)
            elif prev_version != target_version:
                _abort_writer(writer)
                writer, needs_rebuild, target_version = None, True, new_version
                return
            _write_docs(writer, existing_ids, text_batch, self.config, self.custom_tokenizer)
            target_version = new_version

        try:
            try:
                yield feed
            except BaseException:
                if writer is not None:
                    _abort_writer(writer)
                    writer = None
                raise
            if needs_rebuild:
                self._rebuild_from_sqlite(
                    conn, decode_payload, sqlite_store.lexical_version(conn), db_id
                )
            elif writer is not None and target_version is not None:
                try:
                    writer.commit()
                finally:
                    del writer
                self._mark_synced(target_version, db_id, None, reload_needed=True)
                self._write_disk_state(target_version, db_id)
        finally:
            if lock_held and self._lock is not None:
                self._lock.release()

    def commit_batches(
        self,
        conn: Any,
        decode_payload: Callable[[Any], Any],
        updates: Sequence[tuple[list[str], list[tuple[str, str, str | None]], int, int]],
    ) -> None:
        """Commit queued `Index.batch()` lexical updates in one Tantivy commit.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            decode_payload (Callable[[Any], Any]): JSON payload decoder.
            updates (Sequence[tuple[list[str], list[tuple[str, str, str | None]], int, int]]):
                Ordered `(existing_ids, text_batch, prev_version, new_version)`
                entries queued inside `Index.batch()`.
        """
        if self._readonly or not updates:
            return
        total_docs = sum(len(text_batch) for _, text_batch, _, _ in updates)
        if total_docs >= 256:
            with self.bulk_session(conn, decode_payload) as feed:
                for existing_ids, text_batch, prev_version, new_version in updates:
                    feed(existing_ids, text_batch, prev_version, new_version)
            return
        for existing_ids, text_batch, prev_version, new_version in updates:
            self.stage_batch(
                conn,
                decode_payload,
                existing_ids,
                text_batch,
                prev_version,
                new_version,
                auto_flush=False,
            )
        self.flush(conn, decode_payload)

    @contextmanager
    def warm_writer_session(
        self, conn: Any, decode_payload: Callable[[Any], Any]
    ) -> Iterator[None]:
        """Keep a reusable Tantivy `IndexWriter` open across commits.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            decode_payload (Callable[[Any], Any]): JSON payload decoder.

        Yields:
            None: Control while the warm writer session is active.

        Raises:
            PermissionError: If this store was opened with `readonly=True`.
        """
        if self._readonly:
            raise PermissionError("Cannot acquire a writer on a read-only index")
        self._warm_writer_depth += 1
        try:
            yield
        finally:
            self._warm_writer_depth -= 1
            if self._warm_writer_depth == 0:
                try:
                    if (
                        self._pending_docs or self._pending_needs_rebuild
                    ) and sqlite_store.conn_in_transaction(conn) is False:
                        self.flush(conn, decode_payload)
                finally:
                    if not self._warm_writer_enabled:
                        with self._lock or nullcontext():
                            self._release_writer()

    @contextmanager
    def uncommitted_read_scope(self) -> Iterator[None]:
        """Scope an ephemeral in-memory lexical snapshot to one uncommitted read.

        Yields:
            None: Control while the uncommitted snapshot scope is active.
        """
        self._uncommitted_read_depth += 1
        try:
            yield
        finally:
            self._uncommitted_read_depth -= 1
            if self._uncommitted_read_depth == 0:
                self._uncommitted_snapshot = None

    def _ensure_uncommitted_synced(self, conn, decode_payload) -> tantivy.Index:
        """Serve uncommitted lexical reads without mutating disk sidecars or committed state."""
        if self._uncommitted_snapshot is not None:
            return self._uncommitted_snapshot
        db_version, db_id = sqlite_store.lexical_version(conn), sqlite_store.index_id(conn)
        if (
            not self._pending_docs
            and not self._pending_needs_rebuild
            and self._index is not None
            and self._synced_version == db_version
            and self._synced_id == db_id
            and (
                self._dir is None
                or not self._index_on_disk
                or self._disk_aligned_at(db_version, db_id)
            )
        ):
            if self._needs_reload:
                self._index.reload()
                self._needs_reload = False
            return self._index
        mem = analyzers.create_index(self.schema, self.config, self.custom_tokenizer)
        _populate_from_sqlite(
            mem,
            conn,
            decode_payload,
            self.config,
            custom_tokenizer=self.custom_tokenizer,
            threads=self._threads,
            clear_existing=False,
            finalize=False,
        )
        mem.reload()
        if self._uncommitted_read_depth > 0:
            self._uncommitted_snapshot = mem
        return mem

    def _ensure_readonly_synced(self, conn, decode_payload) -> tantivy.Index:
        stamp = sqlite_store.connection_stamp(conn)
        if self._index is not None and self._last_stamp == stamp:
            return self._index
        db_version, db_id = sqlite_store.lexical_version(conn), sqlite_store.index_id(conn)
        if self._dir is not None and self._disk_aligned_at(db_version, db_id):
            try:
                if self._index_on_disk and self._index is not None and self._synced_id == db_id:
                    if self._synced_version != db_version or self._needs_reload:
                        self._index.reload()
                else:
                    self._index = analyzers.open_index(
                        self._dir, self.config, self.custom_tokenizer
                    )
                    self._index_on_disk = True
                self._mark_synced(db_version, db_id, stamp)
                return self._index
            except Exception:  # noqa: BLE001 - fall back to in-memory index on sidecar errors
                self._index, self._index_on_disk = None, False
        if (
            not self._index_on_disk
            and self._index is not None
            and self._synced_version == db_version
            and self._synced_id == db_id
        ):
            self._last_stamp = stamp
            return self._index
        # Disk sidecar is missing or behind SQLite: serve an in-memory copy without touching disk.
        mem = analyzers.create_index(self.schema, self.config, self.custom_tokenizer)
        _populate_from_sqlite(
            mem,
            conn,
            decode_payload,
            self.config,
            custom_tokenizer=self.custom_tokenizer,
            threads=self._threads,
            clear_existing=False,
            finalize=False,
        )
        mem.reload()
        self._index, self._index_on_disk = mem, False
        self._mark_synced(db_version, db_id, stamp)
        return mem

    def ensure_synced(
        self, conn: Any, decode_payload: Callable[[Any], Any], *, committed: bool = True
    ) -> tantivy.Index:
        """Ensure Tantivy matches SQLite `documents` and reload the reader lazily.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            decode_payload (Callable[[Any], Any]): JSON payload decoder.
            committed (bool): When `False`, return an ephemeral in-memory index
                reflecting uncommitted SQLite writes without touching disk.

        Returns:
            tantivy.Index: Synchronized Tantivy index ready for searching.
        """
        if self._readonly:
            return self._ensure_readonly_synced(conn, decode_payload)
        if not committed:
            return self._ensure_uncommitted_synced(conn, decode_payload)
        with self._lock or nullcontext():
            self._handoff_other_stores()
            if self._pending_docs or self._pending_needs_rebuild:
                self.flush(conn, decode_payload)
            stamp = sqlite_store.connection_stamp(conn)
            if self._index is not None and self._last_stamp == stamp:
                if self._needs_reload:
                    self._index.reload()
                    self._needs_reload = False
                return self._index
            db_version, db_id = sqlite_store.lexical_version(conn), sqlite_store.index_id(conn)
            if self._dir is not None:
                if self._disk_aligned_at(db_version, db_id):
                    index = self._ensure_open(db_id)
                    if (
                        self._synced_version != db_version
                        or self._synced_id != db_id
                        or self._needs_reload
                    ):
                        index.reload()
                    self._mark_synced(db_version, db_id, stamp)
                    return index
                if (
                    db_version == 0
                    and self._index is None
                    and not (self._dir / "meta.json").is_file()
                ):
                    index = self._ensure_open(db_id)
                    self._write_disk_state(0, db_id)
                    self._mark_synced(0, db_id, stamp)
                    return index
                self._rebuild_from_sqlite(conn, decode_payload, db_version, db_id)
            elif self._synced_version != db_version or self._synced_id != db_id:
                self._rebuild_from_sqlite(conn, decode_payload, db_version, db_id)
            assert self._index is not None
            if self._needs_reload:
                self._index.reload()
                self._needs_reload = False
            self._last_stamp = stamp
            return self._index

    def invalidate(self) -> None:
        """Force the next read to re-check SQLite's `lexical_version`."""
        self._last_stamp = None
        self._needs_reload = True

    def optimize(self, conn: Any, decode_payload: Callable[[Any], Any]) -> None:
        """Flush writes, wait for segment merges, and remove obsolete files.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            decode_payload (Callable[[Any], Any]): JSON payload decoder.
        """
        with self._lock or nullcontext():
            index = self.ensure_synced(conn, decode_payload)
            self._release_writer()
            writer = index.writer(heap_size=_MIN_HEAP_PER_THREAD, num_threads=1)
            try:
                writer.garbage_collect_files()
                writer.wait_merging_threads()
            finally:
                del writer
            self._needs_reload = True

    def close(self, conn: Any = None, decode_payload: Callable[[Any], Any] | None = None) -> None:
        """Flush pending writes (when safe) and release Tantivy resources.

        Args:
            conn (Any): Optional database connection used to flush pending
                writes before closing.
            decode_payload (Callable[[Any], Any] | None): Optional JSON payload
                decoder used during flush.
        """
        with self._lock or nullcontext():
            try:
                if (
                    not self._readonly
                    and (self._pending_docs or self._pending_needs_rebuild)
                    and conn is not None
                    and sqlite_store.conn_in_transaction(conn) is False
                ):
                    try:
                        self.flush(conn, decode_payload)
                    except BaseException as exc:
                        if not sqlite_store.is_closed_connection_error(exc):
                            raise
            finally:
                self._clear_pending()
                self._uncommitted_snapshot = None
                self._release_writer()
                self._index = None
                self._last_stamp = None
                if self._dir is not None:
                    with _STORE_LOCK:
                        peers = _LIVE_STORES.get(self._dir)
                        if peers is not None:
                            peers.discard(self)
