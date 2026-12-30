"""dowsedb — lexical (Tantivy/BM25), semantic (Numba), and hybrid (RRF) search over SQLite.

Public surface: ``Index.open()``, ``add_model()``, ``index_documents()``,
``index_queries()``, ``batch()``, ``warm_writer()``, ``flush()``, ``optimize()``,
``optimize_fts()``, ``sync()``, ``search()``, ``batch_search()``, ``snippet()``,
``highlight()``, and mapping views ``documents``, ``queries``,
``document_embeddings[_binary|_int4|_int8|_int16|_float]``, and
``query_embeddings[_binary|_int4|_int8|_int16|_float]``.

``search``/``batch_search`` take orthogonal ``mode`` (``"lexical"``, ``"semantic"``,
``"hybrid"``), ``precision`` (``"binary"``, ``"int4"``, ``"int8"``, ``"int16"``,
``"float"``), and ``rerank`` (``False``, ``True`` -> ``"int16"``, or any precision).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import TYPE_CHECKING

from .models import Run, SearchResult, SentenceEmbedding
from .search import lexical as lexical_search
from .search import pipeline as search_pipeline
from .storage import analyzers as lexical_analyzers
from .storage import indexing, vector_store
from .storage import lexical as lexical_store
from .storage import sqlite as sqlite_store
from .storage import vectors as vector_storage
from .storage.tables import EmbeddingTable, PayloadTable, rows_from

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path
    from typing import Self

__all__ = ["Index", "Run", "SearchResult", "SentenceEmbedding"]


class Index:
    """A document + query store supporting lexical (Tantivy/BM25) and, once a
    model is attached, dense/hybrid search.

    Dense search supports binary Hamming distance and int4, int8, int16,
    and float32 cosine similarity.

    Open with :meth:`Index.open`; it doubles as a context manager::

        with Index.open("idx.db") as index:
            index.add_model(SentenceEmbedding())
            index.index_documents("corpus.jsonl", id_field="docid", text_field="text")
            results = index.search("...", mode="hybrid", rerank=True)
    """

    _decode_payload = staticmethod(sqlite_store.json_decoder())

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        backend: str = "sqlite",
        conn=None,
        readonly: bool = False,
        cache_dir: str | Path | None = None,
        wal: bool = False,
        warm_writer: bool = False,
        lexical_threads: int | None = None,
        language: str | None = None,
        languages: str | Iterable[str] | None = None,
        tokenizer=None,
        **connect_kwargs,
    ):
        if readonly and (wal or warm_writer):
            raise ValueError("Cannot combine readonly=True with wal=True or warm_writer=True")
        if conn is not None:
            if backend not in sqlite_store.BACKENDS:
                raise ValueError(
                    f"Unknown backend {backend!r}; expected one of {sqlite_store.BACKENDS}"
                )
            if connect_kwargs:
                raise ValueError("Cannot pass connection options alongside an existing conn")
            self.db_path = db_path
            cache_root = sqlite_store.sidecar_root(self.db_path, cache_dir)
            self.conn = conn
            self._owns_conn = False
        else:
            self.db_path = "idx.db" if db_path is None else db_path
            if readonly and sqlite_store.is_memory_db(self.db_path):
                raise ValueError("Cannot open an in-memory database in readonly mode")
            cache_root = sqlite_store.sidecar_root(self.db_path, cache_dir)
            self.conn = sqlite_store.connect(
                self.db_path, backend=backend, readonly=readonly, **connect_kwargs
            )
            self._owns_conn = True
        self._readonly = readonly
        self._closed = False
        self._warm_writer = warm_writer
        self._lexical_threads = lexical_threads
        self.cache_dir = cache_root
        self._model: SentenceEmbedding | None = None
        self._committed_read = False
        self._batch_depth = 0
        self._batch_lexical_updates: list = []
        self._lexical = None
        self._vectors = vector_store.VectorStore(
            None if cache_root is None else cache_root / "vectors", readonly=readonly
        )
        try:
            if not readonly:
                if wal:
                    sqlite_store.configure_wal(self.conn)
                sqlite_store.create_tables(self.conn)
            lexical_cfg, custom_tok = lexical_analyzers.resolve_lexical_config(
                self.conn,
                language=language,
                languages=languages,
                tokenizer=tokenizer,
                readonly=readonly,
            )
            self._lexical = lexical_store.TantivyStore(
                None if cache_root is None else cache_root / "tantivy",
                config=lexical_cfg,
                custom_tokenizer=custom_tok,
                readonly=readonly,
                warm_writer=warm_writer,
                threads=lexical_threads,
                index_id=sqlite_store.index_id(self.conn),
            )
        except BaseException:
            self._vectors.close()
            if self._lexical is not None:
                self._lexical.close()
            if self._owns_conn:
                self.conn.close()
            raise

    def _check_writable(self) -> None:
        if self._readonly:
            raise sqlite3.OperationalError("attempt to write a readonly database")

    def _check_not_in_transaction(self, action: str) -> None:
        if self.conn.in_transaction:
            raise sqlite3.OperationalError(f"Cannot {action} inside an active transaction")

    @classmethod
    def open(
        cls,
        db_path: str | Path | None = None,
        *,
        fast_json: bool = True,
        backend: str = "sqlite",
        conn=None,
        readonly: bool = False,
        cache_dir: str | Path | None = None,
        wal: bool = False,
        warm_writer: bool = False,
        lexical_threads: int | None = None,
        language: str | None = None,
        languages: str | Iterable[str] | None = None,
        tokenizer=None,
        **connect_kwargs,
    ) -> Index:
        """Open or create an index.

        Defaults to a universal multilingual lexical analyzer and a unified rebuildable
        sidecar (``<db>.dowse/`` or ``cache_dir``) storing Tantivy segments and memmapped
        vector/IVF files. Pass ``readonly=True`` for concurrent read-only handles,
        ``language=...`` / ``languages=...`` / ``tokenizer=...`` for lexical analyzers,
        ``wal=True``, ``warm_writer=True``, ``lexical_threads=N``, ``backend="libsql"``,
        or ``conn=...``.
        """
        index = cls(
            db_path=db_path,
            backend=backend,
            conn=conn,
            readonly=readonly,
            cache_dir=cache_dir,
            wal=wal,
            warm_writer=warm_writer,
            lexical_threads=lexical_threads,
            language=language,
            languages=languages,
            tokenizer=tokenizer,
            **connect_kwargs,
        )
        if not fast_json:
            index._decode_payload = json.loads
        return index

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"Index({self.db_path!r}, documents={len(self.documents)}, queries={len(self.queries)})"
        )

    # -- configuration -------------------------------------------------------

    def add_model(self, model: SentenceEmbedding) -> Index:
        """Register a retrieval model, enabling ``mode="semantic"``/
        ``mode="hybrid"`` search and on-the-fly embedding during indexing.
        Returns ``self`` so it can be chained onto :meth:`open`."""
        self._model = model
        return self

    # -- collections ---------------------------------------------------------

    @property
    def documents(self) -> PayloadTable:
        """Read-only mapping ``{doc_id: document_dict}``."""
        return PayloadTable(self.conn, "documents", self._decode_payload)

    @property
    def queries(self) -> PayloadTable:
        """Read-only mapping ``{query_id: query_dict}``."""
        return PayloadTable(self.conn, "queries", self._decode_payload)

    def _emb_table(self, collection: str, precision: str) -> EmbeddingTable:
        return EmbeddingTable(self.conn, collection, precision)

    document_embeddings = property(
        lambda self: self._emb_table("documents", "int16"),
        doc="Default (int16) document embeddings.",
    )
    document_embeddings_int16 = property(
        lambda self: self._emb_table("documents", "int16"), doc="int16 document embeddings."
    )
    document_embeddings_float = property(
        lambda self: self._emb_table("documents", "float"), doc="float32 document embeddings."
    )
    document_embeddings_binary = property(
        lambda self: self._emb_table("documents", "binary"),
        doc="Packed binary document embeddings.",
    )
    document_embeddings_int8 = property(
        lambda self: self._emb_table("documents", "int8"), doc="int8 document embeddings."
    )
    document_embeddings_int4 = property(
        lambda self: self._emb_table("documents", "int4"), doc="Packed int4 document embeddings."
    )
    query_embeddings = property(
        lambda self: self._emb_table("queries", "int16"), doc="Default (int16) query embeddings."
    )
    query_embeddings_int16 = property(
        lambda self: self._emb_table("queries", "int16"), doc="int16 query embeddings."
    )
    query_embeddings_float = property(
        lambda self: self._emb_table("queries", "float"), doc="float32 query embeddings."
    )
    query_embeddings_binary = property(
        lambda self: self._emb_table("queries", "binary"), doc="Packed binary query embeddings."
    )
    query_embeddings_int8 = property(
        lambda self: self._emb_table("queries", "int8"), doc="int8 query embeddings."
    )
    query_embeddings_int4 = property(
        lambda self: self._emb_table("queries", "int4"), doc="Packed int4 query embeddings."
    )

    # -- indexing ------------------------------------------------------------

    def index_documents(
        self,
        source: str | Path | Iterable[dict],
        id_field: str = "id",
        text_field: str = "text",
        embedding_field: str = "emb",
        batch_size: int = 1000,
        limit: int | None = None,
        store_full_embeddings: bool = False,
        store_int8_embeddings: bool = False,
        store_int16_embeddings: bool = True,
        store_int4_embeddings: bool = False,
        *,
        lang_field: str | None = "lang",
    ) -> None:
        """Index documents for lexical (and, if applicable, dense) search.

        *source* is a JSONL path or any iterable of dict-like rows. When per-document
        ``languages`` stemming is enabled, each row's ``lang_field`` (default ``"lang"``)
        routes it to the matching Snowball stemmer. Each batch commits atomically.
        """
        self._check_writable()
        indexing.index_rows(
            self.conn,
            rows_from(source, self._decode_payload),
            table="documents",
            id_field=id_field,
            text_field=text_field,
            embedding_field=embedding_field,
            batch_size=batch_size,
            limit=limit,
            store_full_embeddings=store_full_embeddings,
            store_int8_embeddings=store_int8_embeddings,
            store_int16_embeddings=store_int16_embeddings,
            store_int4_embeddings=store_int4_embeddings,
            model=self._model,
            lexical_store=self._lexical,
            decode_payload=self._decode_payload,
            in_batch=self._batch_depth > 0,
            batch_lexical_queue=self._batch_lexical_updates,
            lang_field=lang_field,
        )

    def index_queries(
        self,
        source: str | Path | Iterable[dict],
        id_field: str = "id",
        text_field: str = "text",
        embedding_field: str = "emb",
        batch_size: int = 1000,
        limit: int | None = None,
        store_full_embeddings: bool = False,
        store_int8_embeddings: bool = False,
        store_int16_embeddings: bool = True,
        store_int4_embeddings: bool = False,
    ) -> None:
        """Index test queries, mirroring :meth:`index_documents`."""
        self._check_writable()
        indexing.index_rows(
            self.conn,
            rows_from(source, self._decode_payload),
            table="queries",
            id_field=id_field,
            text_field=text_field,
            embedding_field=embedding_field,
            batch_size=batch_size,
            limit=limit,
            store_full_embeddings=store_full_embeddings,
            store_int8_embeddings=store_int8_embeddings,
            store_int16_embeddings=store_int16_embeddings,
            store_int4_embeddings=store_int4_embeddings,
            model=self._model,
            in_batch=self._batch_depth > 0,
        )

    def batch(self):
        """Group multiple indexing/metadata calls into one SQLite transaction and one Tantivy commit."""
        self._check_writable()
        return self._batch_context()

    @contextmanager
    def _batch_context(self):
        self._batch_depth += 1
        outermost = self._batch_depth == 1
        queue_mark = len(self._batch_lexical_updates)
        try:
            with sqlite_store.savepoint(self.conn, immediate=True):
                yield self
        except BaseException:
            del self._batch_lexical_updates[queue_mark:]
            raise
        else:
            if outermost and self._batch_lexical_updates:
                updates = list(self._batch_lexical_updates)
                self._batch_lexical_updates.clear()
                if not self.conn.in_transaction:
                    self._lexical.commit_batches(self.conn, self._decode_payload, updates)
        finally:
            self._batch_depth -= 1

    def warm_writer(self):
        """Keep a reusable Tantivy writer open across commits (fast interleaved writes + lexical reads)."""
        self._check_writable()
        return self._warm_writer_context()

    @contextmanager
    def _warm_writer_context(self):
        with self._lexical.warm_writer_session(self.conn, self._decode_payload):
            yield self

    def flush(self) -> None:
        """Commit any buffered Tantivy writes immediately."""
        self._check_writable()
        self._check_not_in_transaction("flush")
        with sqlite_store.savepoint(self.conn):
            self._lexical.flush(self.conn, self._decode_payload, sync_if_behind=True)

    def optimize(self) -> None:
        """Merge Tantivy segments and compact memmapped vector sidecars (including IVF) to current version."""
        self._check_writable()
        self._check_not_in_transaction("optimize")
        with sqlite_store.savepoint(self.conn):
            indexing.optimize_fts(self.conn, self._lexical, self._decode_payload)
            self._vectors.optimize(self.conn)

    def optimize_fts(self) -> None:
        """Merge Tantivy index segments after bulk edits. Run on a writable index."""
        self._check_writable()
        self._check_not_in_transaction("optimize_fts")
        with sqlite_store.savepoint(self.conn):
            indexing.optimize_fts(self.conn, self._lexical, self._decode_payload)

    def update_metadata(
        self,
        updates: Mapping,
        *,
        id_field: str = "id",
        text_field: str = "text",
        embedding_field: str = "emb",
    ) -> None:
        """Patch top-level document fields in one transaction, preserving indexed text and vectors.

        Map each existing document ID to its metadata changes. Supply the same field
        names used for indexing. A missing document or invalid patch rolls back the batch.
        """
        self._check_writable()
        indexing.update_metadata(
            self.conn,
            self.documents,
            self._vectors,
            updates,
            id_field=id_field,
            text_field=text_field,
            embedding_field=embedding_field,
            protect_lang=bool(self._lexical.config.languages),
        )

    # -- search --------------------------------------------------------------

    @sqlite_store.read_transaction
    def search(
        self,
        query: str,
        mode: str = "lexical",
        top_k: int = 10,
        rerank: bool | str = False,
        precision: str = "binary",
        rerank_depth: int = 200,
        candidate_limit: int = 50,
        rrf_k: int = 60,
        raw: bool = False,
        *,
        query_embedding=None,
        nprobe: int | None = None,
        fuzzy: bool | int = False,
        prefix: bool = False,
        language: str | None = None,
    ) -> list[SearchResult]:
        """Run one query and return a ranked list of :class:`SearchResult`."""
        return search_pipeline.search_one(
            self,
            query,
            mode=mode,
            top_k=top_k,
            rerank=rerank,
            precision=precision,
            rerank_depth=rerank_depth,
            candidate_limit=candidate_limit,
            rrf_k=rrf_k,
            raw=raw,
            query_embedding=query_embedding,
            nprobe=nprobe,
            fuzzy=fuzzy,
            prefix=prefix,
            language=language,
        )

    @sqlite_store.read_transaction
    def batch_search(
        self,
        queries: str | list[str] | None = None,
        mode: str = "lexical",
        top_k: int = 10,
        rerank: bool | str = False,
        precision: str = "binary",
        rerank_depth: int = 200,
        candidate_limit: int = 50,
        rrf_k: int = 60,
        raw: bool = False,
        *,
        include_documents: bool = True,
        nprobe: int | None = None,
        fuzzy: bool | int = False,
        prefix: bool = False,
        language: str | None = None,
    ) -> Run:
        """Run many stored queries and return a :class:`Run`."""
        return search_pipeline.batch_search(
            self,
            queries,
            mode=mode,
            top_k=top_k,
            rerank=rerank,
            precision=precision,
            rerank_depth=rerank_depth,
            candidate_limit=candidate_limit,
            rrf_k=rrf_k,
            raw=raw,
            include_documents=include_documents,
            nprobe=nprobe,
            fuzzy=fuzzy,
            prefix=prefix,
            language=language,
        )

    # -- text extras: snippets / highlighting --------------------------------

    @sqlite_store.read_transaction
    def snippet(
        self,
        query: str,
        pre: str = "<b>",
        post: str = "</b>",
        ellipsis: str = "...",
        max_tokens: int = 30,
        limit: int = 20,
        *,
        language: str | None = None,
    ) -> list[SearchResult]:
        """Short fragments of matching documents with match markup, via Tantivy."""
        return lexical_search.snippet(
            self.conn,
            self._lexical,
            self._decode_payload,
            query,
            pre=pre,
            post=post,
            ellipsis=ellipsis,
            max_tokens=max_tokens,
            limit=limit,
            language=language,
            committed=self._committed_read,
        )

    @sqlite_store.read_transaction
    def highlight(
        self,
        query: str,
        pre: str = "<b>",
        post: str = "</b>",
        limit: int = 20,
        *,
        language: str | None = None,
    ) -> list[SearchResult]:
        """Full document text with match markup."""
        return lexical_search.highlight(
            self.conn,
            self._lexical,
            self._decode_payload,
            query,
            pre=pre,
            post=post,
            limit=limit,
            language=language,
            committed=self._committed_read,
        )

    # -- internal hooks ------------------------------------------------------

    def _dimension(self, table: str) -> int | None:
        return vector_storage.vector_dimension(self.conn, table)

    def _matrix(self, precision: str, dim: int):
        return self._vectors.get(self.conn, precision, dim)

    def sync(self) -> None:
        """Synchronize a libSQL embedded replica with its remote primary and refresh cached indexes."""
        if self._readonly:
            raise NotImplementedError("sync() is not supported on readonly indexes")
        sync_fn = getattr(self.conn, "sync", None)
        if sync_fn is None:
            raise NotImplementedError("sync() is only supported on libsql connections")
        self._check_not_in_transaction("sync")
        with sqlite_store.savepoint(self.conn):
            self._lexical.flush(self.conn, self._decode_payload, sync_if_behind=True)
        sync_fn()
        # In-process replica sync may not bump PRAGMA data_version on the same handle.
        self._vectors.clear()
        synced_raw = sqlite_store.lexical_config(self.conn)
        if synced_raw is not None:
            synced_cfg = lexical_analyzers.LexicalConfig.from_json(synced_raw)
            if synced_cfg != self._lexical.config and synced_cfg.mode != "custom":
                self._lexical.close()
                self._lexical = lexical_store.TantivyStore(
                    None if self.cache_dir is None else self.cache_dir / "tantivy",
                    config=synced_cfg,
                    readonly=self._readonly,
                    warm_writer=self._warm_writer,
                    threads=self._lexical_threads,
                    index_id=sqlite_store.index_id(self.conn),
                )
                return
        self._lexical.invalidate()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._lexical is not None:
                self._lexical.close(self.conn, self._decode_payload)
        finally:
            self._vectors.close()
            if self._owns_conn:
                self.conn.close()
