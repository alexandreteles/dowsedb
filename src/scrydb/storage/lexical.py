"""Tantivy-backed full-text (BM25) index synchronized with SQLite documents."""
from __future__ import annotations

import re
import shutil
import weakref
from contextlib import contextmanager
from pathlib import Path

import tantivy

from ..vector.parallel import available_cores
from . import sqlite as sqlite_store

# Allowlist, not a blocklist: keep only word characters so arbitrary user
# text never triggers query parser syntax errors.
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_VERSION_FILE = ".scry_version"
_MIN_HEAP_PER_THREAD = 15_000_000
_BULK_HEAP_PER_THREAD = 32_000_000
_MAX_AUTO_THREADS = 8
_PENDING_FLUSH_DOCS = 1000

# Process-local registry so multiple Index handles on the same directory
# flush pending writes / hand off warm writers cleanly without LockBusy.
_LIVE_STORES: dict[Path, weakref.WeakSet["TantivyStore"]] = {}


def _build_schema() -> tantivy.Schema:
    builder = tantivy.SchemaBuilder()
    builder.add_text_field("id", stored=True, tokenizer_name="raw")
    # Raw document text already lives in SQLite documents.payload; avoid duplicating it on disk.
    builder.add_text_field("text", stored=False, tokenizer_name="en_stem")
    return builder.build()


_SCHEMA = _build_schema()


def terms(text: str) -> "list[str]":
    return _WORD_RE.findall(text.lower())


def quote_term(term: str) -> str:
    """Turn *term* into a Tantivy double-quoted string literal."""
    return '"' + term.replace('"', '""') + '"'


def as_or_query(text: str) -> str:
    """Turn arbitrary free-form text into a safe Tantivy OR query expression."""
    extracted = terms(text)
    if not extracted:
        return ""
    return " OR ".join(quote_term(term) for term in extracted)


def sidecar_path(db_path: "str | Path | None") -> "Path | None":
    """Return the on-disk Tantivy sidecar directory for *db_path*, or ``None`` for in-memory stores."""
    if db_path is None:
        return None
    raw = str(db_path)
    if not raw or raw == ":memory:" or raw.startswith("file::memory:"):
        return None
    return Path(f"{raw}.tantivy")


def _writer_config(doc_count: int, configured_threads: "int | None" = None) -> tuple[int, int]:
    if configured_threads is not None:
        threads = configured_threads
        heap_per_thread = _MIN_HEAP_PER_THREAD if doc_count < 256 else _BULK_HEAP_PER_THREAD
        return heap_per_thread * threads, threads
    if doc_count < 256:
        return _MIN_HEAP_PER_THREAD, 1
    max_threads = max(1, min(available_cores(), _MAX_AUTO_THREADS))
    threads = max(1, min(max_threads, doc_count // 128))
    return _BULK_HEAP_PER_THREAD * threads, threads


class TantivyStore:
    """Manages a local or in-memory Tantivy index synchronized with SQLite ``documents``.

    Small document updates are buffered in Python after SQLite commits and flushed
    lazily on the next lexical read, explicit ``flush()``, ``close()``, or once the
    buffer reaches ``_PENDING_FLUSH_DOCS``. Reader reloads are also deferred until read.
    """

    def __init__(
        self,
        directory: "Path | None",
        *,
        readonly: bool = False,
        warm_writer: bool = False,
        threads: "int | None" = None,
    ):
        if threads is not None and (isinstance(threads, bool) or threads < 1):
            raise ValueError("lexical_threads must be a positive integer")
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
        self._pending_docs: dict[str, str] = {}
        self._pending_conn = None
        self._pending_decode = None

        if self._dir is None:
            self._index = tantivy.Index(_SCHEMA)
            self._synced_version = 0
        elif readonly:
            self._index = tantivy.Index.open(str(self._dir))
        else:
            _LIVE_STORES.setdefault(self._dir, weakref.WeakSet()).add(self)
            if self._dir.exists() and (self._dir / "meta.json").is_file():
                self._index = tantivy.Index.open(str(self._dir))
                self._synced_version = self._read_disk_version()

    @classmethod
    def open_readonly(cls, directory: Path) -> "TantivyStore":
        return cls(directory, readonly=True)

    @classmethod
    def build_snapshot(cls, conn, decode_payload, directory: Path, *, threads: "int | None" = None) -> None:
        """Build a clean, merged Tantivy index at *directory* from *conn*'s documents table."""
        directory.mkdir(parents=True, exist_ok=True)
        index = tantivy.Index(_SCHEMA, path=str(directory))
        doc_count, = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        heap, num_threads = _writer_config(doc_count, threads)
        writer = index.writer(heap_size=heap, num_threads=num_threads)
        try:
            for doc_id, text in sqlite_store.iter_document_texts(conn, decode_payload):
                writer.add_document(tantivy.Document(id=doc_id, text=text))
            writer.commit()
            writer.garbage_collect_files()
            writer.wait_merging_threads()
        finally:
            del writer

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

    def _version_path(self) -> "Path | None":
        return None if self._dir is None else self._dir / _VERSION_FILE

    def _read_disk_version(self) -> "int | None":
        path = self._version_path()
        if path is None or not path.is_file():
            return None
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except ValueError:
            return None

    def _write_disk_version(self, version: int) -> None:
        path = self._version_path()
        if path is not None:
            path.write_text(str(version), encoding="utf-8")

    def _ensure_open(self) -> tantivy.Index:
        if self._index is not None:
            return self._index
        assert self._dir is not None
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index = tantivy.Index(_SCHEMA, path=str(self._dir))
        return self._index

    def _rebuild_from_sqlite(self, conn, decode_payload, target_version: int) -> None:
        self._handoff_other_stores()
        self._release_writer(wait_merges=True)
        self._clear_pending()
        if self._dir is not None:
            self._index = None
            if self._dir.exists():
                shutil.rmtree(self._dir)
            self._dir.mkdir(parents=True, exist_ok=True)
            index = tantivy.Index(_SCHEMA, path=str(self._dir))
        else:
            index = tantivy.Index(_SCHEMA)

        doc_count, = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        heap, num_threads = _writer_config(doc_count, self._threads)
        writer = index.writer(heap_size=heap, num_threads=num_threads)
        try:
            for doc_id, text in sqlite_store.iter_document_texts(conn, decode_payload):
                writer.add_document(tantivy.Document(id=doc_id, text=text))
            writer.commit()
            if self._dir is not None:
                writer.wait_merging_threads()
        finally:
            del writer
        self._index = index
        self._synced_version = target_version
        self._needs_reload = True
        self._write_disk_version(target_version)

    def stage_batch(
        self,
        conn,
        decode_payload,
        existing_ids: "list[str]",
        text_batch: "list[tuple[str, str]]",
        prev_version: int,
        new_version: int,
    ) -> None:
        """Buffer a committed SQLite document batch for deferred Tantivy commit."""
        if not text_batch:
            return
        if self._pending_base_version is None:
            self._pending_base_version = prev_version
        self._pending_target_version = new_version
        self._pending_deletes.update(existing_ids)
        for doc_id, text in text_batch:
            self._pending_docs[doc_id] = text
        self._pending_conn = conn
        self._pending_decode = decode_payload
        self._last_stamp = None
        if len(self._pending_docs) >= _PENDING_FLUSH_DOCS:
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
        docs = list(self._pending_docs.items())
        self._clear_pending()

        if self._dir is not None:
            disk_version = self._read_disk_version()
            if disk_version == target_version and (self._dir / "meta.json").is_file():
                self._ensure_open()
                self._synced_version = target_version
                self._needs_reload = True
                return
            if disk_version == base_version and (self._dir / "meta.json").is_file():
                index = self._ensure_open()
                self._synced_version = base_version
            elif base_version == 0 and not (self._dir / "meta.json").is_file():
                index = self._ensure_open()
                self._synced_version = 0
                self._write_disk_version(0)
            else:
                self._rebuild_from_sqlite(conn, decode_payload, sqlite_store.lexical_version(conn))
                return
        else:
            if self._synced_version != base_version:
                self._rebuild_from_sqlite(conn, decode_payload, sqlite_store.lexical_version(conn))
                return
            assert self._index is not None
            index = self._index

        heap, num_threads = _writer_config(len(docs), self._threads)
        writer = self._writer
        if writer is None or (num_threads > self._writer_threads and len(docs) >= 256):
            self._release_writer()
            writer = index.writer(heap_size=heap, num_threads=num_threads)
            if self._keep_writer_alive:
                self._writer = writer
                self._writer_threads = num_threads
        try:
            for doc_id in deletes:
                writer.delete_documents_by_term("id", doc_id)
            for doc_id, text in docs:
                writer.add_document(tantivy.Document(id=doc_id, text=text))
            writer.commit()
        finally:
            if writer is not self._writer:
                del writer

        self._synced_version = target_version
        self._needs_reload = True
        self._write_disk_version(target_version)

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
            disk_version = self._read_disk_version()
            if disk_version == db_version and (self._dir / "meta.json").is_file():
                index = self._ensure_open()
                if self._synced_version != db_version or self._needs_reload:
                    index.reload()
                    self._synced_version = db_version
                    self._needs_reload = False
                self._last_stamp = stamp
                return index
            if db_version == 0 and self._index is None:
                index = self._ensure_open()
                self._synced_version = 0
                self._write_disk_version(0)
                self._needs_reload = False
                self._last_stamp = stamp
                return index
            self._rebuild_from_sqlite(conn, decode_payload, db_version)
            assert self._index is not None
            self._index.reload()
            self._needs_reload = False
            self._last_stamp = stamp
            return self._index

        if self._synced_version != db_version:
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

    def _parse(self, index: tantivy.Index, query: str, *, raw: bool):
        expr = query.strip() if raw else as_or_query(query)
        if not expr:
            return None
        return index.parse_query(expr, ["text"])

    def rank(self, conn, decode_payload, query: str, limit: int, *, raw: bool = False):
        if limit <= 0:
            return []
        index = self.ensure_synced(conn, decode_payload)
        parsed = self._parse(index, query, raw=raw)
        if parsed is None:
            return []
        searcher = index.searcher()
        if searcher.num_docs == 0:
            return []
        hits = searcher.search(parsed, limit).hits
        ranked = [(searcher.doc(addr).get_first("id"), float(score)) for score, addr in hits]
        # Deterministic tie-breaking by ascending external ID on equal BM25 scores.
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return [(doc_id, {"score": score}) for doc_id, score in ranked]

    def prepare_markup(self, conn, decode_payload, query: str, limit: int):
        """Return ``(searcher, parsed_query, schema, doc_ids)`` for snippet/highlight rendering."""
        if limit <= 0:
            return None
        index = self.ensure_synced(conn, decode_payload)
        parsed = self._parse(index, query, raw=False)
        if parsed is None:
            return None
        searcher = index.searcher()
        if searcher.num_docs == 0:
            return None
        hits = searcher.search(parsed, limit).hits
        if not hits:
            return None
        doc_ids = [searcher.doc(addr).get_first("id") for _, addr in hits]
        return searcher, parsed, _SCHEMA, doc_ids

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
