"""Core `Index` API for lexical, semantic, and hybrid search over SQLite.

`Index` is the main public entry point for `dowsedb`. It coordinates SQLite
or `libsql` persistence with a rebuildable local sidecar (`<db>.dowse/` or
`cache_dir`) for Tantivy full-text segments and memory-mapped vector/IVF files.

Search calls (`Index.search` and `Index.batch_search`) accept three
independent options:

- `mode`: `"lexical"` (Tantivy BM25), `"semantic"` (vector ranking), or
  `"hybrid"` (Reciprocal Rank Fusion of both).
- `precision`: `"binary"`, `"int4"`, `"int8"`, `"int16"`, or `"float"`.
- `rerank`: `False`, `True` (shorthand for `"int16"`), or a precision name.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Any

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
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from pathlib import Path
    from typing import Self

__all__ = ["Index", "Run", "SearchResult", "SentenceEmbedding"]


class Index:
    """Document and query index for lexical, semantic, and hybrid search.

    Lexical search uses Tantivy BM25 with multilingual normalization by default.
    Semantic search supports binary Hamming distance and int4, int8, int16, and
    float32 cosine similarity. Hybrid search combines lexical and semantic
    ranks with Reciprocal Rank Fusion (RRF).

    Open an index with `Index.open` and use it as a context manager:

    ```python
    from dowsedb import Index, SentenceEmbedding

    with Index.open("idx.db") as index:
        index.add_model(SentenceEmbedding())
        index.index_documents("corpus.jsonl", id_field="docid", text_field="text")
        results = index.search("some query", mode="hybrid", rerank=True)
    ```

    Attributes:
        db_path (str | Path | None): Database file path, `":memory:"`, remote
            URL, or `None` when wrapping a caller connection.
        conn (Any): Underlying SQLite or `libsql` DB-API connection.
        cache_dir (Path | None): Resolved sidecar directory holding `tantivy/`
            and `vectors/`, or `None` for in-memory and uncached remote indexes.
    """

    _decode_payload = staticmethod(sqlite_store.json_decoder())

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        backend: str = "sqlite",
        conn: Any = None,
        readonly: bool = False,
        cache_dir: str | Path | None = None,
        wal: bool = False,
        warm_writer: bool = False,
        lexical_threads: int | None = None,
        language: str | None = None,
        languages: str | Iterable[str] | None = None,
        tokenizer: Any = None,
        **connect_kwargs: Any,
    ) -> None:
        """Create or open an index instance.

        Prefer `Index.open` in user code when you also want to configure
        `fast_json`.

        Args:
            db_path (str | Path | None): Path to the SQLite or `libsql`
                database, `":memory:"`, or a remote `libsql` URL. Defaults to
                `"idx.db"` when `conn` is `None`.
            backend (str): Database backend name, `"sqlite"` or `"libsql"`.
            conn (Any): Existing DB-API connection to wrap. `Index.close` will
                not close a caller-owned connection.
            readonly (bool): Open the database and sidecars in read-only mode.
            cache_dir (str | Path | None): Override directory for rebuildable
                Tantivy and vector sidecar files. Defaults to `<db>.dowse/`.
            wal (bool): Enable SQLite WAL journal mode and `synchronous=NORMAL`.
            warm_writer (bool): Keep a reusable Tantivy writer open across
                commits.
            lexical_threads (int | None): Positive Tantivy indexing thread
                count override.
            language (str | None): `"multilingual"` or a Snowball stemmer
                language name or ISO 639-1 code.
            languages (str | Iterable[str] | None): Per-document Snowball
                stemming languages (for example `("en", "de", "pt")`, `"en,de"`,
                or `"all"`).
            tokenizer (Any): Custom `tantivy.TextAnalyzer` or Python callable
                `fn(text) -> tokens`.
            **connect_kwargs (Any): Extra keyword arguments forwarded to
                `sqlite3.connect` or `libsql.connect`.

        Raises:
            ValueError: If options conflict (such as `readonly=True` with
                `wal=True`, `warm_writer=True`, or an in-memory database), if
                `backend`, `lexical_threads`, `language`, `languages`, or
                `cache_dir` is invalid, or if a read-only lexical config
                mismatches the stored database config.
            TypeError: If `tokenizer` is neither a `tantivy.TextAnalyzer` nor
                callable.
            ImportError: If `backend="libsql"` and `libsql` is not installed.
            sqlite3.Error: If the database connection or schema setup fails.
        """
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
        conn: Any = None,
        readonly: bool = False,
        cache_dir: str | Path | None = None,
        wal: bool = False,
        warm_writer: bool = False,
        lexical_threads: int | None = None,
        language: str | None = None,
        languages: str | Iterable[str] | None = None,
        tokenizer: Any = None,
        **connect_kwargs: Any,
    ) -> Index:
        """Open or create an index.

        Defaults to a universal multilingual lexical analyzer and a unified
        rebuildable sidecar (`<db>.dowse/` or `cache_dir`) storing Tantivy
        segments and memory-mapped vector/IVF files.

        Args:
            db_path (str | Path | None): Path to the SQLite or `libsql`
                database, `":memory:"`, or a remote `libsql` URL. Defaults to
                `"idx.db"` when `conn` is `None`.
            fast_json (bool): Use `msgspec` JSON decoding when available. Pass
                `False` to force standard-library `json.loads`.
            backend (str): Database backend name, `"sqlite"` or `"libsql"`.
            conn (Any): Existing DB-API connection to wrap.
            readonly (bool): Open the database and sidecars in read-only mode.
            cache_dir (str | Path | None): Override directory for rebuildable
                sidecar files.
            wal (bool): Enable SQLite WAL journal mode and `synchronous=NORMAL`.
            warm_writer (bool): Keep a reusable Tantivy writer open across
                commits.
            lexical_threads (int | None): Positive Tantivy indexing thread
                count override.
            language (str | None): `"multilingual"` or a Snowball stemmer
                language name or ISO 639-1 code.
            languages (str | Iterable[str] | None): Per-document Snowball
                stemming languages (for example `("en", "de", "pt")` or `"all"`).
            tokenizer (Any): Custom `tantivy.TextAnalyzer` or Python callable
                `fn(text) -> tokens`.
            **connect_kwargs (Any): Extra keyword arguments forwarded to the
                database backend's `connect()` function.

        Returns:
            Index: Opened `Index` instance.

        Raises:
            ValueError: If options conflict or are invalid.
            TypeError: If `tokenizer` is neither a `tantivy.TextAnalyzer` nor
                callable.
            ImportError: If `backend="libsql"` and `libsql` is not installed.
            sqlite3.Error: If the database connection or schema setup fails.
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
        """Enter the context manager and return this index.

        Returns:
            Self: This `Index` instance.
        """
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the index on context manager exit.

        Args:
            *exc_info (object): Exception tuple supplied by Python.
        """
        self.close()

    def __repr__(self) -> str:
        """Return a summary string with database path and collection sizes.

        Returns:
            str: String representation of this `Index`.
        """
        return (
            f"Index({self.db_path!r}, documents={len(self.documents)}, queries={len(self.queries)})"
        )

    # -- configuration -------------------------------------------------------

    def add_model(self, model: SentenceEmbedding) -> Index:
        """Attach a retrieval model for dense encoding and search.

        Enables `mode="semantic"` and `mode="hybrid"` search without stored
        query vectors, and encodes text automatically during
        `index_documents` and `index_queries`.

        Args:
            model (SentenceEmbedding): Embedding model implementing
                `encode_documents` and `encode_queries`.

        Returns:
            Index: This `Index` instance for method chaining.
        """
        self._model = model
        return self

    # -- collections ---------------------------------------------------------

    @property
    def documents(self) -> PayloadTable:
        """Read-only mapping `{doc_id: document_dict}` over stored documents.

        Returns:
            PayloadTable: Mapping view of the `documents` table.
        """
        return PayloadTable(self.conn, "documents", self._decode_payload)

    @property
    def queries(self) -> PayloadTable:
        """Read-only mapping `{query_id: query_dict}` over stored queries.

        Returns:
            PayloadTable: Mapping view of the `queries` table.
        """
        return PayloadTable(self.conn, "queries", self._decode_payload)

    def _emb_table(self, collection: str, precision: str) -> EmbeddingTable:
        return EmbeddingTable(self.conn, collection, precision)

    @property
    def document_embeddings(self) -> EmbeddingTable:
        """Read-only mapping of default (`int16`) document embeddings.

        Returns:
            EmbeddingTable: Mapping `{doc_id: numpy.ndarray}` with dtype `int16`.
        """
        return self._emb_table("documents", "int16")

    @property
    def document_embeddings_int16(self) -> EmbeddingTable:
        """Read-only mapping of `int16` document embeddings.

        Returns:
            EmbeddingTable: Mapping `{doc_id: numpy.ndarray}` with dtype `int16`.
        """
        return self._emb_table("documents", "int16")

    @property
    def document_embeddings_float(self) -> EmbeddingTable:
        """Read-only mapping of `float32` document embeddings.

        Returns:
            EmbeddingTable: Mapping `{doc_id: numpy.ndarray}` with dtype `float32`.
        """
        return self._emb_table("documents", "float")

    @property
    def document_embeddings_binary(self) -> EmbeddingTable:
        """Read-only mapping of packed binary document embeddings.

        Returns:
            EmbeddingTable: Mapping `{doc_id: numpy.ndarray}` with dtype `uint8`.
        """
        return self._emb_table("documents", "binary")

    @property
    def document_embeddings_int8(self) -> EmbeddingTable:
        """Read-only mapping of `int8` document embeddings.

        Returns:
            EmbeddingTable: Mapping `{doc_id: numpy.ndarray}` with dtype `int8`.
        """
        return self._emb_table("documents", "int8")

    @property
    def document_embeddings_int4(self) -> EmbeddingTable:
        """Read-only mapping of packed `int4` document embeddings.

        Returns:
            EmbeddingTable: Mapping `{doc_id: numpy.ndarray}` with dtype `uint8`.
        """
        return self._emb_table("documents", "int4")

    @property
    def query_embeddings(self) -> EmbeddingTable:
        """Read-only mapping of default (`int16`) query embeddings.

        Returns:
            EmbeddingTable: Mapping `{query_id: numpy.ndarray}` with dtype `int16`.
        """
        return self._emb_table("queries", "int16")

    @property
    def query_embeddings_int16(self) -> EmbeddingTable:
        """Read-only mapping of `int16` query embeddings.

        Returns:
            EmbeddingTable: Mapping `{query_id: numpy.ndarray}` with dtype `int16`.
        """
        return self._emb_table("queries", "int16")

    @property
    def query_embeddings_float(self) -> EmbeddingTable:
        """Read-only mapping of `float32` query embeddings.

        Returns:
            EmbeddingTable: Mapping `{query_id: numpy.ndarray}` with dtype `float32`.
        """
        return self._emb_table("queries", "float")

    @property
    def query_embeddings_binary(self) -> EmbeddingTable:
        """Read-only mapping of packed binary query embeddings.

        Returns:
            EmbeddingTable: Mapping `{query_id: numpy.ndarray}` with dtype `uint8`.
        """
        return self._emb_table("queries", "binary")

    @property
    def query_embeddings_int8(self) -> EmbeddingTable:
        """Read-only mapping of `int8` query embeddings.

        Returns:
            EmbeddingTable: Mapping `{query_id: numpy.ndarray}` with dtype `int8`.
        """
        return self._emb_table("queries", "int8")

    @property
    def query_embeddings_int4(self) -> EmbeddingTable:
        """Read-only mapping of packed `int4` query embeddings.

        Returns:
            EmbeddingTable: Mapping `{query_id: numpy.ndarray}` with dtype `uint8`.
        """
        return self._emb_table("queries", "int4")

    # -- indexing ------------------------------------------------------------

    def index_documents(
        self,
        source: str | Path | Iterable[dict[str, Any]],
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
        """Index documents for lexical and optional dense search.

        Upserts each batch atomically in SQLite while preserving existing
        rowids. When precomputed embeddings are present (or a model is attached
        via `add_model`), binary vectors are always stored alongside any enabled
        higher-precision copies.

        Args:
            source (str | Path | Iterable[dict[str, Any]]): Path to a UTF-8
                JSONL file, an iterable of dict-like rows, or a pandas
                DataFrame.
            id_field (str): Key containing the external document ID.
            text_field (str): Key containing the searchable document text.
            embedding_field (str): Optional key containing a precomputed float
                embedding vector.
            batch_size (int): Positive number of rows per write batch.
            limit (int | None): Optional maximum number of rows to read.
            store_full_embeddings (bool): Store `float32` vectors.
            store_int8_embeddings (bool): Store `int8` vectors.
            store_int16_embeddings (bool): Store `int16` vectors.
            store_int4_embeddings (bool): Store packed `int4` vectors.
            lang_field (str | None): Row key supplying per-document language
                tags when `languages` stemming is active.

        Raises:
            sqlite3.OperationalError: If the index is read-only or if vector
                dimensions do not match the existing vector table.
            ValueError: If `batch_size < 1`, an embedding is non-finite or out
                of bounds, a DataFrame has duplicate columns, or the encoder
                returns the wrong number of vectors.
            KeyError: If a row misses `id_field` or `text_field`.
            TypeError: If `source` is not a supported path or iterable.
            OSError: If a JSONL file path cannot be read.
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
        source: str | Path | Iterable[dict[str, Any]],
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
        """Index queries for `batch_search`.

        Mirrors `index_documents`, except `text_field` is optional when rows
        carry precomputed embeddings for semantic-only batch search.

        Args:
            source (str | Path | Iterable[dict[str, Any]]): Path to a UTF-8
                JSONL file, an iterable of dict-like rows, or a pandas
                DataFrame.
            id_field (str): Key containing the external query ID.
            text_field (str): Key containing the query text when present.
            embedding_field (str): Optional key containing a precomputed float
                embedding vector.
            batch_size (int): Positive number of rows per write batch.
            limit (int | None): Optional maximum number of rows to read.
            store_full_embeddings (bool): Store `float32` query vectors.
            store_int8_embeddings (bool): Store `int8` query vectors.
            store_int16_embeddings (bool): Store `int16` query vectors.
            store_int4_embeddings (bool): Store packed `int4` query vectors.

        Raises:
            sqlite3.OperationalError: If the index is read-only or if vector
                dimensions do not match the existing vector table.
            ValueError: If `batch_size < 1`, an embedding is invalid, a
                DataFrame has duplicate columns, or the encoder returns the
                wrong number of vectors.
            KeyError: If a row misses `id_field`.
            TypeError: If `source` is not a supported path or iterable.
            OSError: If a JSONL file path cannot be read.
        """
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

    def batch(self) -> AbstractContextManager[Index]:
        """Group multiple write calls into one transaction and Tantivy commit.

        On rollback, queued Tantivy updates for the rolled-back scope are
        discarded.

        Returns:
            contextlib.AbstractContextManager[Index]: Context manager that
                yields this `Index`.

        Raises:
            sqlite3.OperationalError: If the index is read-only.
        """
        self._check_writable()
        return self._batch_context()

    @contextmanager
    def _batch_context(self) -> Iterator[Index]:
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

    def warm_writer(self) -> AbstractContextManager[Index]:
        """Keep a reusable Tantivy writer open across commits.

        Use this context manager for interleaved write and lexical search loops
        to avoid reopening a Tantivy writer on every commit.

        Returns:
            contextlib.AbstractContextManager[Index]: Context manager that
                yields this `Index`.

        Raises:
            sqlite3.OperationalError: If the index is read-only.
        """
        self._check_writable()
        return self._warm_writer_context()

    @contextmanager
    def _warm_writer_context(self) -> Iterator[Index]:
        with self._lexical.warm_writer_session(self.conn, self._decode_payload):
            yield self

    def flush(self) -> None:
        """Commit buffered Tantivy writes immediately.

        Raises:
            sqlite3.OperationalError: If the index is read-only or inside an
                active transaction.
        """
        self._check_writable()
        self._check_not_in_transaction("flush")
        with sqlite_store.savepoint(self.conn):
            self._lexical.flush(self.conn, self._decode_payload, sync_if_behind=True)

    def optimize(self) -> None:
        """Compact Tantivy segments and memory-mapped vector/IVF sidecars.

        Rebuilds vector sidecar files to the current database version and
        removes obsolete Tantivy and vector generations.

        Raises:
            sqlite3.OperationalError: If the index is read-only or inside an
                active transaction.
        """
        self._check_writable()
        self._check_not_in_transaction("optimize")
        with sqlite_store.savepoint(self.conn):
            indexing.optimize_fts(self.conn, self._lexical, self._decode_payload)
            self._vectors.optimize(self.conn)

    def optimize_fts(self) -> None:
        """Merge Tantivy segments and remove obsolete segment files.

        Does not rebuild vector sidecars.

        Raises:
            sqlite3.OperationalError: If the index is read-only or inside an
                active transaction.
        """
        self._check_writable()
        self._check_not_in_transaction("optimize_fts")
        with sqlite_store.savepoint(self.conn):
            indexing.optimize_fts(self.conn, self._lexical, self._decode_payload)

    def update_metadata(
        self,
        updates: Mapping[str, Mapping[str, Any]],
        *,
        id_field: str = "id",
        text_field: str = "text",
        embedding_field: str = "emb",
    ) -> None:
        """Patch non-indexed document fields in one transaction.

        Updates top-level keys in stored document payloads without rebuilding
        Tantivy or vector sidecars. Pass the same field names used during
        `index_documents`. Any error rolls back the whole update.

        Args:
            updates (Mapping[str, Mapping[str, Any]]): Mapping from existing
                document ID to its top-level field patch.
            id_field (str): Document ID field name used when indexing.
            text_field (str): Document text field name used when indexing.
            embedding_field (str): Embedding field name used when indexing.

        Raises:
            sqlite3.OperationalError: If the index is read-only.
            KeyError: If any document ID in `updates` does not exist.
            ValueError: If a patch is not a mapping, touches a protected
                indexed field (including the document's `lang_field` when
                per-document stemming is enabled), or uses mismatched field
                names.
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
        query_embedding: Sequence[float] | Any = None,
        nprobe: int | None = None,
        fuzzy: bool | int = False,
        prefix: bool = False,
        language: str | None = None,
    ) -> list[SearchResult]:
        """Run one search query and return ranked hits.

        Args:
            query (str): Query text. May be empty when `mode="semantic"` and
                `query_embedding` is supplied.
            mode (str): Retrieval mode: `"lexical"`, `"semantic"`, or
                `"hybrid"`.
            top_k (int): Non-negative maximum number of hits to return.
            rerank (bool | str): Second-stage vector reranking precision.
                `False` disables reranking, `True` selects `"int16"`, or pass
                `"binary"`, `"int4"`, `"int8"`, `"int16"`, or `"float"`.
            precision (str): First-stage vector precision for semantic and
                hybrid modes (`"binary"`, `"int4"`, `"int8"`, `"int16"`, or
                `"float"`).
            rerank_depth (int): Non-negative number of first-stage candidates
                scored during reranking.
            candidate_limit (int): Non-negative number of hits per branch in
                hybrid RRF fusion.
            rrf_k (int): Positive Reciprocal Rank Fusion smoothing constant.
            raw (bool): Interpret `query` directly as Tantivy query syntax.
            query_embedding (Sequence[float] | Any): Optional precomputed 1-D
                finite float query vector.
            nprobe (int | None): Optional positive IVF cluster probe count for
                approximate `int16` or `float` search. Omit for exact search.
            fuzzy (bool | int): Lexical Levenshtein edit distance: `False`/`0`,
                `True`/`1`, or `2`.
            prefix (bool): Enable lexical prefix matching on word fields.
            language (str | None): Optional query language hint when
                per-document `languages` stemming is active.

        Returns:
            list[SearchResult]: Ranked search results with document payloads.

        Raises:
            ValueError: If `mode`, `precision`, `rerank`, `top_k`,
                `rerank_depth`, `candidate_limit`, `rrf_k`, `nprobe`, `fuzzy`,
                `prefix`, `language`, or `query_embedding` is invalid, or if
                `rerank` equals `precision` in semantic mode.
            RuntimeError: If a required document vector index is missing or if
                no model or `query_embedding` can encode the query.
            sqlite3.OperationalError: If the query vector dimension does not
                match the indexed document vector dimension.
        """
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
        """Run stored queries in batch and return a `Run`.

        Uses compatible stored query vectors before calling the attached model.
        Pass `include_documents=False` to skip payload loading when only IDs
        and scores are needed for a TREC run.

        Args:
            queries (str | list[str] | None): Stored query ID, list of query
                IDs, or `None` to search all stored queries.
            mode (str): Retrieval mode: `"lexical"`, `"semantic"`, or
                `"hybrid"`.
            top_k (int): Non-negative maximum number of hits per query.
            rerank (bool | str): Second-stage vector reranking precision
                (`False`, `True` for `"int16"`, or a precision name).
            precision (str): First-stage vector precision for semantic and
                hybrid modes.
            rerank_depth (int): Non-negative number of first-stage candidates
                scored during reranking.
            candidate_limit (int): Non-negative number of hits per branch in
                hybrid RRF fusion.
            rrf_k (int): Positive Reciprocal Rank Fusion smoothing constant.
            raw (bool): Interpret stored query text as Tantivy query syntax.
            include_documents (bool): Include decoded `document` dicts on each
                `SearchResult`.
            nprobe (int | None): Optional positive IVF cluster probe count for
                approximate `int16` or `float` search.
            fuzzy (bool | int): Lexical Levenshtein edit distance (`False`/`0`,
                `True`/`1`, or `2`).
            prefix (bool): Enable lexical prefix matching on word fields.
            language (str | None): Optional query language hint when
                per-document `languages` stemming is active.

        Returns:
            Run: Mapping `{query_id: [SearchResult, ...]}` with TREC and
                DataFrame export methods.

        Raises:
            ValueError: If search options are invalid, a query misses required
                text or embeddings, or `rerank` equals `precision` in semantic
                mode.
            RuntimeError: If a required document vector index is missing or a
                query needs encoding without an attached model.
            sqlite3.OperationalError: If query and document vector dimensions
                do not match.
        """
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
        """Return short fragments of matching documents with match markup.

        Preserves UTF-8 byte offsets when rendering Tantivy match spans.

        Args:
            query (str): Lexical query text.
            pre (str): Markup prefix inserted before each matched span.
            post (str): Markup suffix inserted after each matched span.
            ellipsis (str): Marker added at truncated fragment edges.
            max_tokens (int): Approximate token budget for each snippet window
                (clamped to `1..64` tokens).
            limit (int): Maximum number of matching documents to return.
            language (str | None): Optional query language hint when
                per-document `languages` stemming is active.

        Returns:
            list[SearchResult]: Hits with `id`, `snippet`, and `document`
                fields.

        Raises:
            ValueError: If `language` is not a supported stemmer language.
        """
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
        """Return full document text with lexical match markup.

        Preserves UTF-8 byte offsets when rendering Tantivy match spans.

        Args:
            query (str): Lexical query text.
            pre (str): Markup prefix inserted before each matched span.
            post (str): Markup suffix inserted after each matched span.
            limit (int): Maximum number of matching documents to return.
            language (str | None): Optional query language hint when
                per-document `languages` stemming is active.

        Returns:
            list[SearchResult]: Hits with `id`, `highlight`, and `document`
                fields.

        Raises:
            ValueError: If `language` is not a supported stemmer language.
        """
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
        """Synchronize a `libsql` embedded replica and refresh cached sidecars.

        Flushes buffered Tantivy writes before calling `conn.sync()`, clears
        cached vector matrices, and reloads or recreates the Tantivy store if
        the synced lexical configuration changed.

        Raises:
            NotImplementedError: If the index is read-only or the underlying
                connection does not expose a `sync()` method.
            sqlite3.OperationalError: If called inside an active transaction.
        """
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
        """Flush buffered Tantivy writes and release sidecar and DB resources.

        Safe to call more than once. Closes the database connection only when
        this `Index` opened it (caller-supplied `conn` handles stay open).
        """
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
