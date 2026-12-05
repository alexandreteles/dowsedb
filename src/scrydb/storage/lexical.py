"""Tantivy-backed full-text (BM25) index synchronized with SQLite documents."""
from __future__ import annotations

import re
import shutil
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
_MAX_INDEX_THREADS = 4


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


def _writer_config(batch_size: int) -> tuple[int, int]:
    threads = 1 if batch_size < 256 else max(1, min(_MAX_INDEX_THREADS, available_cores()))
    return _MIN_HEAP_PER_THREAD * threads, threads


def _render_spans(raw_bytes: bytes, spans: "list[tuple[int, int]]", pre: str, post: str) -> str:
    if not spans:
        return raw_bytes.decode("utf-8")
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if start < cursor or end > len(raw_bytes):
            continue
        parts.append(raw_bytes[cursor:start].decode("utf-8"))
        parts.append(pre)
        parts.append(raw_bytes[start:end].decode("utf-8"))
        parts.append(post)
        cursor = end
    parts.append(raw_bytes[cursor:].decode("utf-8"))
    return "".join(parts)


class TantivyStore:
    """Manages a local or in-memory Tantivy index kept in sync with SQLite ``documents``."""

    def __init__(self, directory: "Path | None", *, readonly: bool = False):
        self._dir = directory
        self._readonly = readonly
        self._index: "tantivy.Index | None" = None
        self._synced_version: "int | None" = None
        self._last_stamp: "tuple[int, int] | None" = None
        if directory is None:
            self._index = tantivy.Index(_SCHEMA)
            self._synced_version = 0
        elif readonly:
            self._index = tantivy.Index.open(str(directory))
        elif directory.exists() and (directory / "meta.json").is_file():
            self._index = tantivy.Index.open(str(directory))
            self._synced_version = self._read_disk_version()

    @classmethod
    def open_readonly(cls, directory: Path) -> "TantivyStore":
        return cls(directory, readonly=True)

    @classmethod
    def build_snapshot(cls, conn, decode_payload, directory: Path) -> None:
        """Build a clean, merged Tantivy index at *directory* from *conn*'s documents table."""
        directory.mkdir(parents=True, exist_ok=True)
        index = tantivy.Index(_SCHEMA, path=str(directory))
        doc_count, = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        heap, threads = _writer_config(doc_count)
        writer = index.writer(heap_size=heap, num_threads=threads)
        try:
            for doc_id, text in sqlite_store.iter_document_texts(conn, decode_payload):
                writer.add_document(tantivy.Document(id=doc_id, text=text))
            writer.commit()
            writer.garbage_collect_files()
            writer.wait_merging_threads()
        finally:
            del writer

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
        if self._dir is not None:
            self._index = None
            if self._dir.exists():
                shutil.rmtree(self._dir)
            self._dir.mkdir(parents=True, exist_ok=True)
            index = tantivy.Index(_SCHEMA, path=str(self._dir))
        else:
            index = tantivy.Index(_SCHEMA)

        doc_count, = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        heap, threads = _writer_config(doc_count)
        writer = index.writer(heap_size=heap, num_threads=threads)
        try:
            for doc_id, text in sqlite_store.iter_document_texts(conn, decode_payload):
                writer.add_document(tantivy.Document(id=doc_id, text=text))
            writer.commit()
        finally:
            del writer
        index.reload()
        self._index = index
        self._synced_version = target_version
        self._write_disk_version(target_version)

    def ensure_synced(self, conn, decode_payload) -> tantivy.Index:
        """Guarantee Tantivy matches the committed SQLite ``documents`` table."""
        if self._readonly:
            assert self._index is not None
            return self._index
        stamp = sqlite_store.connection_stamp(conn)
        if self._index is not None and self._last_stamp == stamp:
            return self._index
        db_version = sqlite_store.lexical_version(conn)
        if self._dir is not None:
            disk_version = self._read_disk_version()
            if disk_version == db_version and (self._dir / "meta.json").is_file():
                index = self._ensure_open()
                if self._synced_version != db_version:
                    index.reload()
                    self._synced_version = db_version
                self._last_stamp = stamp
                return index
            if db_version == 0 and self._index is None:
                # Fresh empty index: avoid creating the sidecar directory until documents arrive.
                self._index = self._ensure_open()
                self._synced_version = 0
                self._write_disk_version(0)
                self._last_stamp = stamp
                return self._index
            self._rebuild_from_sqlite(conn, decode_payload, db_version)
            self._last_stamp = stamp
            return self._index

        if self._synced_version != db_version:
            self._rebuild_from_sqlite(conn, decode_payload, db_version)
        self._last_stamp = stamp
        return self._index

    def invalidate(self) -> None:
        """Force the next read to re-check SQLite's lexical version (e.g. after replica sync)."""
        self._last_stamp = None

    @contextmanager
    def write_session(self, conn, decode_payload, expected_batch_size: int, expected_version: int):
        """Hold one Tantivy writer across batches of an ``index_documents`` call.

        Returns ``(apply_batch, needs_first_batch)``; when the sidecar was missing or stale
        relative to *expected_version*, a full rebuild from SQLite already includes the
        just-committed first batch so the caller skips re-adding it.
        """
        needs_first_batch = True
        if self._dir is not None:
            disk_version = self._read_disk_version()
            if disk_version == expected_version and (self._dir / "meta.json").is_file():
                index = self._ensure_open()
                if self._synced_version != expected_version:
                    index.reload()
                    self._synced_version = expected_version
            elif expected_version == 0 and not (self._dir / "meta.json").is_file():
                index = self._ensure_open()
                self._synced_version = 0
                self._write_disk_version(0)
            else:
                current_version = sqlite_store.lexical_version(conn)
                self._rebuild_from_sqlite(conn, decode_payload, current_version)
                index = self._index
                assert index is not None
                needs_first_batch = False
        else:
            if self._synced_version != expected_version:
                current_version = sqlite_store.lexical_version(conn)
                self._rebuild_from_sqlite(conn, decode_payload, current_version)
                needs_first_batch = False
            assert self._index is not None
            index = self._index

        heap, threads = _writer_config(expected_batch_size)
        writer = index.writer(heap_size=heap, num_threads=threads)

        def apply_batch(existing_ids: "list[str]", text_batch: "list[tuple[str, str]]", new_version: int) -> None:
            for doc_id in existing_ids:
                writer.delete_documents_by_term("id", doc_id)
            for doc_id, text in text_batch:
                writer.add_document(tantivy.Document(id=doc_id, text=text))
            writer.commit()
            self._synced_version = new_version
            self._write_disk_version(new_version)

        try:
            yield apply_batch, needs_first_batch
        finally:
            del writer
            index.reload()
            self._last_stamp = sqlite_store.connection_stamp(conn)

    def optimize(self, conn, decode_payload) -> None:
        """Wait for background segment merges and remove obsolete segment files."""
        index = self.ensure_synced(conn, decode_payload)
        writer = index.writer(heap_size=_MIN_HEAP_PER_THREAD, num_threads=1)
        try:
            writer.garbage_collect_files()
            writer.wait_merging_threads()
        finally:
            del writer
        index.reload()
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

    def snippet_hits(
        self,
        conn,
        decode_payload,
        query: str,
        *,
        pre: str = "<b>",
        post: str = "</b>",
        ellipsis: str = "...",
        max_tokens: int = 30,
        limit: int = 20,
    ) -> "list[tuple[str, dict, str]]":
        if limit <= 0:
            return []
        index = self.ensure_synced(conn, decode_payload)
        parsed = self._parse(index, query, raw=False)
        if parsed is None:
            return []
        searcher = index.searcher()
        if searcher.num_docs == 0:
            return []
        hits = searcher.search(parsed, limit).hits
        if not hits:
            return []
        doc_ids = [searcher.doc(addr).get_first("id") for _, addr in hits]
        docs = sqlite_store.document_texts_for_ids(conn, doc_ids, decode_payload)
        generator = tantivy.SnippetGenerator.create(searcher, parsed, _SCHEMA, "text")
        bounded_tokens = max(1, min(int(max_tokens), 64))
        generator.set_max_num_chars(bounded_tokens * 6)

        output = []
        for doc_id in doc_ids:
            if doc_id not in docs:
                continue
            payload, text = docs[doc_id]
            snip = generator.snippet_from_doc(tantivy.Document(text=text))
            frag_bytes = snip.fragment().encode("utf-8")
            spans = [(span.start, span.end) for span in snip.highlighted()]
            rendered = _render_spans(frag_bytes, spans, pre, post)
            frag_range = snip.fragment_range()
            if frag_range.start > 0:
                rendered = ellipsis + rendered
            if frag_range.end < len(text.encode("utf-8")):
                rendered = rendered + ellipsis
            output.append((doc_id, payload, rendered))
        return output

    def highlight_hits(
        self,
        conn,
        decode_payload,
        query: str,
        *,
        pre: str = "<b>",
        post: str = "</b>",
        limit: int = 20,
    ) -> "list[tuple[str, dict, str]]":
        if limit <= 0:
            return []
        index = self.ensure_synced(conn, decode_payload)
        parsed = self._parse(index, query, raw=False)
        if parsed is None:
            return []
        searcher = index.searcher()
        if searcher.num_docs == 0:
            return []
        hits = searcher.search(parsed, limit).hits
        if not hits:
            return []
        doc_ids = [searcher.doc(addr).get_first("id") for _, addr in hits]
        docs = sqlite_store.document_texts_for_ids(conn, doc_ids, decode_payload)
        generator = tantivy.SnippetGenerator.create(searcher, parsed, _SCHEMA, "text")

        output = []
        for doc_id in doc_ids:
            if doc_id not in docs:
                continue
            payload, text = docs[doc_id]
            raw_bytes = text.encode("utf-8")
            generator.set_max_num_chars(max(16, len(raw_bytes) + 64))
            snip = generator.snippet_from_doc(tantivy.Document(text=text))
            base = snip.fragment_range().start
            spans = [(base + span.start, base + span.end) for span in snip.highlighted()]
            output.append((doc_id, payload, _render_spans(raw_bytes, spans, pre, post)))
        return output

    def close(self) -> None:
        self._index = None
        self._last_stamp = None
