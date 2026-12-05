"""
scrydb — lexical, semantic, and hybrid search built on SQLite.

Public surface
--------------
    Index.open(path)                      -- open/create an index (pass
                                              backend="libsql" or conn=...
                                              for opt-in libSQL / Turso replicas)
    index.sync()                          -- pull latest state on a libSQL replica
    index.add_model(model)                -- opt in to dense search
    index.index_documents(source, ...)    -- index a JSONL path or any
                                              iterable of dict-like rows
    index.index_queries(source, ...)      -- same, for the query side
    index.search(query, mode=...)         -- one query in, ranked list out
    index.batch_search(queries=..., mode=...)  -- many queries -> Run
    index.documents[id] / index.queries[id]    -- mapping-style lookups
    index.document_embeddings[id] / index.query_embeddings[id]
                                           -- mapping-style int16 embedding lookups
                                              (``_binary``/``_int4``/``_int8``/``_int16``/
                                              ``_float`` variants per precision)
    run.write_trec(path, tag=...)         -- TREC run file
    run.to_dataframe()                    -- pandas, for analysis/eval

``search``/``batch_search`` take ``mode`` ("lexical", "semantic", or
"hybrid"), ``precision`` ("binary", "int4", "int8", "int16", or "float" --
which vector representation ``mode="semantic"``/the semantic side of
``mode="hybrid"`` ranks with), and ``rerank`` (``False``, ``"binary"``,
``"int4"``, ``"int8"``, ``"int16"``, ``"float"``, or ``True`` as a shorthand
for ``"int16"``), which together select any standard strategy, e.g.:

    BM25                              mode="lexical",  rerank=False
    BM25 >> Binary/Hamming            mode="lexical",  rerank="binary"
    BM25 >> Int4                      mode="lexical",  rerank="int4"
    BM25 >> Int8                      mode="lexical",  rerank="int8"
    BM25 >> Int16/Cosine              mode="lexical",  rerank="int16"
    BM25 >> Float/Cosine              mode="lexical",  rerank="float"
    Binary/Hamming                    mode="semantic", precision="binary"
    Int4                              mode="semantic", precision="int4"
    Int8                              mode="semantic", precision="int8"
    Int16/Cosine                      mode="semantic", precision="int16"
    Float/Cosine                      mode="semantic", precision="float"
    Binary >> Int16/Cosine            mode="semantic", precision="binary", rerank=True
    Hybrid/RRF                        mode="hybrid"

Lexical search (BM25, snippets, highlighting) is powered by Tantivy in a
sidecar directory alongside the SQLite database (or inside each Snapshot
directory). Vector search (binary Hamming and int4/int8/int16/float cosine) is
powered by Numba kernels over SQLite tables and memory-mapped snapshots.

Requires: numpy, numba, tantivy, faiss-cpu, tqdm, msgspec (on CPython), pandas
(for ``to_dataframe``), sentence-transformers (only exercised when a model is
attached or precomputed embeddings are indexed/searched).
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from .models import Run, SearchResult, SentenceEmbedding
from .search import lexical as lexical_search
from .search import pipeline as search_pipeline
from .storage import indexing
from .storage import lexical as lexical_store
from .storage import sqlite as sqlite_store
from .storage import vectors as vector_storage
from .storage.tables import EmbeddingTable, PayloadTable, rows_from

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
        db_path: "str | Path | None" = None,
        *,
        backend: str = "sqlite",
        conn=None,
        **connect_kwargs,
    ):
        if conn is not None:
            if backend not in sqlite_store.BACKENDS:
                raise ValueError(f"Unknown backend {backend!r}; expected one of {sqlite_store.BACKENDS}")
            if connect_kwargs:
                raise ValueError("Cannot pass connection options alongside an existing conn")
            self.db_path = db_path
            self.conn = conn
            self._owns_conn = False
        else:
            self.db_path = "idx.db" if db_path is None else db_path
            self.conn = sqlite_store.connect(self.db_path, backend=backend, **connect_kwargs)
            self._owns_conn = True
        try:
            self._configure()
            sqlite_store.create_tables(self.conn)
            self._lexical = lexical_store.TantivyStore(lexical_store.sidecar_path(self.db_path))
        except BaseException:
            if self._owns_conn:
                self.conn.close()
            raise

    def _configure(self) -> None:
        self._model: "SentenceEmbedding | None" = None
        self._committed_read = False
        self._live_cache = vector_storage.LiveCache()

    @classmethod
    def open(
        cls,
        db_path: "str | Path | None" = None,
        *,
        fast_json: bool = True,
        backend: str = "sqlite",
        conn=None,
        **connect_kwargs,
    ) -> "Index":
        """Open or create an index.

        Use ``fast_json=False`` for the standard JSON decoder, ``backend="libsql"``
        (with optional ``libsql.connect`` keyword arguments such as ``sync_url``
        and ``auth_token``) for opt-in libSQL / Turso embedded replicas, or pass
        a pre-opened DB-API connection via ``conn``.
        """
        kwargs = dict(backend=backend, **connect_kwargs)
        if conn is not None:
            kwargs["conn"] = conn
        index = cls(db_path=db_path, **kwargs)
        if not fast_json:
            index._decode_payload = json.loads
        return index

    def __enter__(self) -> "Index":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Index({self.db_path!r}, documents={len(self.documents)}, queries={len(self.queries)})"

    # -- configuration -------------------------------------------------------

    def add_model(self, model: SentenceEmbedding) -> "Index":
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

    @property
    def document_embeddings(self) -> EmbeddingTable:
        """Read-only mapping ``{doc_id: int16 ndarray}`` of default int16-quantized
        document embeddings (requires ``store_int16_embeddings=True``)."""
        return EmbeddingTable(self.conn, "documents", "int16")

    @property
    def document_embeddings_int16(self) -> EmbeddingTable:
        """Read-only mapping ``{doc_id: int16 ndarray}`` of int16-quantized
        document embeddings (requires ``store_int16_embeddings=True``)."""
        return EmbeddingTable(self.conn, "documents", "int16")

    @property
    def document_embeddings_float(self) -> EmbeddingTable:
        """Read-only mapping ``{doc_id: float32 ndarray}`` of full-precision
        document embeddings (requires ``store_full_embeddings=True``)."""
        return EmbeddingTable(self.conn, "documents", "float")

    @property
    def document_embeddings_binary(self) -> EmbeddingTable:
        """Read-only mapping ``{doc_id: uint8 ndarray}`` of binary-quantized
        (packed-bit) document embeddings."""
        return EmbeddingTable(self.conn, "documents", "binary")

    @property
    def document_embeddings_int8(self) -> EmbeddingTable:
        """Read-only mapping ``{doc_id: int8 ndarray}`` of int8-quantized
        document embeddings (requires ``store_int8_embeddings=True``)."""
        return EmbeddingTable(self.conn, "documents", "int8")

    @property
    def document_embeddings_int4(self) -> EmbeddingTable:
        """Read-only mapping ``{doc_id: uint8 ndarray}`` of packed int4-quantized
        document embeddings (requires ``store_int4_embeddings=True``)."""
        return EmbeddingTable(self.conn, "documents", "int4")

    @property
    def query_embeddings(self) -> EmbeddingTable:
        """Read-only mapping ``{query_id: int16 ndarray}`` of default int16-quantized
        query embeddings (requires ``store_int16_embeddings=True``)."""
        return EmbeddingTable(self.conn, "queries", "int16")

    @property
    def query_embeddings_int16(self) -> EmbeddingTable:
        """Read-only mapping ``{query_id: int16 ndarray}`` of int16-quantized
        query embeddings (requires ``store_int16_embeddings=True``)."""
        return EmbeddingTable(self.conn, "queries", "int16")

    @property
    def query_embeddings_float(self) -> EmbeddingTable:
        """Read-only mapping ``{query_id: float32 ndarray}`` of full-precision
        query embeddings (requires ``store_full_embeddings=True``)."""
        return EmbeddingTable(self.conn, "queries", "float")

    @property
    def query_embeddings_binary(self) -> EmbeddingTable:
        """Read-only mapping ``{query_id: uint8 ndarray}`` of binary-quantized
        (packed-bit) query embeddings."""
        return EmbeddingTable(self.conn, "queries", "binary")

    @property
    def query_embeddings_int8(self) -> EmbeddingTable:
        """Read-only mapping ``{query_id: int8 ndarray}`` of int8-quantized
        query embeddings (requires ``store_int8_embeddings=True``)."""
        return EmbeddingTable(self.conn, "queries", "int8")

    @property
    def query_embeddings_int4(self) -> EmbeddingTable:
        """Read-only mapping ``{query_id: uint8 ndarray}`` of packed int4-quantized
        query embeddings (requires ``store_int4_embeddings=True``)."""
        return EmbeddingTable(self.conn, "queries", "int4")

    # -- indexing ------------------------------------------------------------

    def index_documents(
        self,
        source: "str | Path | Iterable[dict]",
        id_field: str = "id",
        text_field: str = "text",
        embedding_field: str = "emb",
        batch_size: int = 1000,
        limit: "int | None" = None,
        store_full_embeddings: bool = False,
        store_int8_embeddings: bool = False,
        store_int16_embeddings: bool = True,
        store_int4_embeddings: bool = False,
    ) -> None:
        """Index documents for lexical (and, if applicable, dense) search.

        *source* is a JSONL path or any iterable of dict-like rows. Per row,
        dense indexing happens automatically when either the row already has
        ``embedding_field`` (default ``"emb"``) or a model has been registered
        via :meth:`add_model`. An upsert replaces the entire record and removes
        omitted vector precisions. Each batch commits atomically.
        """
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
        )

    def index_queries(
        self,
        source: "str | Path | Iterable[dict]",
        id_field: str = "id",
        text_field: str = "text",
        embedding_field: str = "emb",
        batch_size: int = 1000,
        limit: "int | None" = None,
        store_full_embeddings: bool = False,
        store_int8_embeddings: bool = False,
        store_int16_embeddings: bool = True,
        store_int4_embeddings: bool = False,
    ) -> None:
        """Index test queries, mirroring :meth:`index_documents`."""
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
            lexical_store=self._lexical,
            decode_payload=self._decode_payload,
        )

    def optimize_fts(self) -> None:
        """Merge Tantivy index segments after bulk edits. Run on a writable index."""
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
        indexing.update_metadata(
            self.conn,
            self.documents,
            self._live_cache,
            updates,
            id_field=id_field,
            text_field=text_field,
            embedding_field=embedding_field,
        )

    # -- search --------------------------------------------------------------

    @sqlite_store.read_transaction
    def search(
        self,
        query: str,
        mode: str = "lexical",
        top_k: int = 10,
        rerank: "bool | str" = False,
        precision: str = "binary",
        rerank_depth: int = 200,
        candidate_limit: int = 50,
        rrf_k: int = 60,
        raw: bool = False,
        *,
        query_embedding=None,
        nprobe: "int | None" = None,
    ) -> "list[SearchResult]":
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
        )

    @sqlite_store.read_transaction
    def batch_search(
        self,
        queries: "str | list[str] | None" = None,
        mode: str = "lexical",
        top_k: int = 10,
        rerank: "bool | str" = False,
        precision: str = "binary",
        rerank_depth: int = 200,
        candidate_limit: int = 50,
        rrf_k: int = 60,
        raw: bool = False,
        *,
        include_documents: bool = True,
        nprobe: "int | None" = None,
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
        )

    # -- text extras: snippets / highlighting --------------------------------

    def snippet(
        self,
        query: str,
        pre: str = "<b>",
        post: str = "</b>",
        ellipsis: str = "...",
        max_tokens: int = 30,
        limit: int = 20,
    ) -> "list[SearchResult]":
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
        )

    def highlight(
        self,
        query: str,
        pre: str = "<b>",
        post: str = "</b>",
        limit: int = 20,
    ) -> "list[SearchResult]":
        """Full document text with match markup."""
        return lexical_search.highlight(
            self.conn,
            self._lexical,
            self._decode_payload,
            query,
            pre=pre,
            post=post,
            limit=limit,
        )

    # -- internal hooks shared with Snapshot ---------------------------------

    def _is_snapshot(self) -> bool:
        return sqlite_store.is_snapshot(self.conn)

    def _dimension(self, table: str) -> "int | None":
        return vector_storage.vector_dimension(self.conn, table)

    def _matrix(self, precision: str, dim: int):
        return self._live_cache.get(self.conn, precision, dim)

    def sync(self) -> None:
        """Synchronize a libSQL embedded replica with its remote primary and refresh cached indexes."""
        sync_fn = getattr(self.conn, "sync", None)
        if sync_fn is None:
            raise NotImplementedError("sync() is only supported on libsql connections")
        sync_fn()
        # In-process replica sync may not bump PRAGMA data_version on the same handle.
        self._live_cache.clear()
        self._lexical.invalidate()

    def close(self) -> None:
        if self._owns_conn:
            self.conn.close()
        self._live_cache.clear()
        self._lexical.close()
