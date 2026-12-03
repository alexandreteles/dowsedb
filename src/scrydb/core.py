"""
scrydb — lexical, semantic, and hybrid search built on SQLite.

Public surface
--------------
    Index.open(path)                      -- open/create an index
    index.add_model(model)                -- opt in to dense search
    index.index_documents(source, ...)    -- index a JSONL path or any
                                              iterable of dict-like rows
    index.index_queries(source, ...)      -- same, for the query side
    index.search(query, mode=...)         -- one query in, ranked list out
    index.batch_search(queries=..., mode=...)  -- many queries -> Run
    index.documents[id] / index.queries[id]    -- mapping-style lookups
    index.document_embeddings[id] / index.query_embeddings[id]
                                           -- mapping-style embedding lookups
                                              (``_binary``/``_int8`` variants
                                              for the quantized vectors)
    run.write_trec(path, tag=...)         -- TREC run file
    run.to_dataframe()                    -- pandas, for analysis/eval

``search``/``batch_search`` take ``mode`` ("lexical", "semantic", or
"hybrid"), ``precision`` ("binary", "int8", or "float" -- which vector
representation ``mode="semantic"``/the semantic side of ``mode="hybrid"``
ranks with), and ``rerank`` (``False``, ``"binary"``, ``"int8"``,
``"float"``, or ``True`` as a synonym for ``"float"``; the legacy
``"hamming"``/``"cosine"`` spellings are accepted as aliases for
``"binary"``/``"float"``), which together select any of a dozen standard
strategies, e.g.:

    BM25                              mode="lexical",  rerank=False
    BM25 >> Binary/Hamming            mode="lexical",  rerank="binary"
    BM25 >> Int8                      mode="lexical",  rerank="int8"
    BM25 >> Float/Cosine              mode="lexical",  rerank="float"
    Binary/Hamming                    mode="semantic", precision="binary"
    Int8                              mode="semantic", precision="int8"
    Float/Cosine                      mode="semantic", precision="float"
    Binary >> Float/Cosine            mode="semantic", precision="binary", rerank="float"
    Hybrid/RRF                        mode="hybrid"

Vector indexes use SQLite, sqlite-vector and sqlite-vec.

Requires: numpy, tqdm, sqlite-vec, sqliteai-vector, msgspec (on CPython), pandas (for ``to_dataframe``),
sentence-transformers (only exercised when a model is attached or
precomputed embeddings are indexed/searched).
"""

from __future__ import annotations

import heapq
import json
import os
import re
import sqlite3
import warnings
from collections.abc import Iterable, Mapping
from contextlib import closing, contextmanager
from functools import wraps
from itertools import islice, repeat
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator

import numpy as np
import sqlite_vec
from tqdm import tqdm

from . import _storage
from ._matrix import workspace


# ===========================================================================
# Vector precisions -- the three ways an embedding can be stored/searched
# by the public search and rerank methods.
# ===========================================================================

_PRECISIONS = ("binary", "int8", "float")

# Legacy/ergonomic spellings from the Hamming-distance-based v0.1.x API,
# kept working as aliases: "hamming" was always binary/ubinary search,
# "cosine" was always full-precision.
_PRECISION_ALIASES = {"hamming": "binary", "cosine": "float"}

# SQL expressions (one ``?`` placeholder each) that turn a *raw float32
# vector* blob into the form stored in each precision's vec0 column.
# Binary quantization is a per-dimension sign bit (scale-invariant); int8
# quantization maps a [-1, 1] range onto the 256 int8 buckets, so the
# vector is L2-normalized first via ``vec_normalize()`` -- otherwise
# embeddings with any dimension outside [-1, 1] would saturate.
_QUANTIZE_EXPR = {
    "binary": "vec_quantize_binary(vec_f32(?))",
    "int8": "vec_quantize_int8(vec_normalize(vec_f32(?)), 'unit')",
    "float": "vec_f32(?)",
}

# SQL expressions (one ``?`` placeholder each) that tag an *already
# quantized* blob (e.g. one fetched back out of a vec0 column) with the
# right element type for use as a MATCH operand -- a raw BLOB parameter is
# ambiguous to sqlite-vec without this.
_CAST_EXPR = {
    "binary": "vec_bit(?)",
    "int8": "vec_int8(?)",
    "float": "vec_f32(?)",
}

# ``vec0`` column definitions per precision, parameterized by dimension.
# int8/float use cosine distance so results are reported as a similarity
# (1 - distance); bit columns are always compared by Hamming distance.
_COLUMN_DEF = {
    "binary": lambda dim: f"embedding bit[{dim}]",
    "int8": lambda dim: f"embedding int8[{dim}] distance_metric=cosine",
    "float": lambda dim: f"embedding float[{dim}] distance_metric=cosine",
}

# The result field each precision's base/rerank ranking is reported under.
_SCORE_FIELD = {
    "binary": "hamming_distance",
    "int8": "int8_similarity",
    "float": "cosine_similarity",
}

# numpy dtype used to decode a precision's stored embedding blob back into
# an array (see _EmbeddingTable).
_NUMPY_DTYPE = {"binary": np.uint8, "int8": np.int8, "float": np.float32}


@contextmanager
def _savepoint(conn):
    conn.execute("SAVEPOINT scry_edit")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK TO scry_edit")
        raise
    finally:
        conn.execute("RELEASE scry_edit")


def _read_transaction(method):
    @wraps(method)
    def read(self, *args, **kwargs):
        if not self._native or self.conn.in_transaction:
            return method(self, *args, **kwargs)
        changes = self.conn.total_changes
        with _savepoint(self.conn):
            self._committed_read = True
            try:
                return method(self, *args, **kwargs)
            finally:
                self._committed_read = False
                if self.conn.total_changes != changes:
                    self._live_floats.clear()
    return read


def _supplied_vectors(value, mode, rerank):
    if value is None:
        return None
    if mode == "lexical" and not rerank:
        raise ValueError("query_embedding requires semantic search, hybrid search, or reranking")
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("query_embedding must be a nonempty, finite, one-dimensional vector")
    return {"float": vector.tobytes()}


def _normalize_precision(value: str) -> str:
    value = _PRECISION_ALIASES.get(value, value)
    if value not in _PRECISIONS:
        raise ValueError(
            f"Invalid precision {value!r}; expected 'binary', 'int8', or 'float' "
            "(legacy aliases 'hamming'/'cosine' are also accepted)."
        )
    return value


def _score_from_distance(precision: str, distance: float):
    if precision == "binary":
        return int(round(distance))
    return 1.0 - distance  # cosine distance -> cosine similarity


def _ranked_distances(precision, rows):
    field = _SCORE_FIELD[precision]
    return [(doc_id, {field: _score_from_distance(precision, distance)}) for doc_id, distance in rows]


# ===========================================================================
# Query text helpers
# ===========================================================================

# Allowlist, not a blocklist: keep only word characters as terms and
# discard everything else. We don't need to know what FTS5 considers
# "special" — nothing outside \w ever reaches the query string.
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _terms(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _quote(term: str) -> str:
    # Turn `term` into an FTS5 string literal. Inside double quotes the
    # only character with syntactic meaning is `"` itself, escaped by
    # doubling — everything else is inert, so this is safe regardless of
    # what FTS5's grammar does or doesn't treat as special.
    return '"' + term.replace('"', '""') + '"'


def _as_or_query(text: str) -> str:
    """Turn arbitrary free-form text into a safe FTS5 MATCH expression
    that OR-matches any of its words."""
    terms = _terms(text)
    if not terms:
        return ""  # MATCH '' is itself a syntax error — caller must check
    return " OR ".join(_quote(t) for t in terms)


# ===========================================================================
# Result types
# ===========================================================================

class SearchResult(Mapping):
    """One ranked hit.

    Supports both attribute access (``r.id``, ``r.document``) and
    dict-like access (``r["id"]``, ``r.get("cosine_similarity")``,
    ``dict(r)``), so results drop straight into pandas/JSON without a
    conversion step.
    """

    __slots__ = ("_data",)

    def __init__(self, **fields: Any):
        object.__setattr__(self, "_data", fields)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"SearchResult({self._data!r})"


class Run(dict):
    """Batch-search output: ``{query_id: [SearchResult, ...]}``.

    A thin ``dict`` subclass carrying its own evaluation-oriented
    conveniences, so batch results are self-contained instead of needing a
    separate free function that has to guess their shape.
    """

    # Recognized score fields, in priority order, and whether a *lower*
    # value means *better* (so it must be negated to become higher-is-better
    # for the TREC SCORE column). Rerank fields (cosine_similarity,
    # int8_similarity, hamming_distance) must outrank the plain lexical
    # "score": _rerank_vec() merges a reranked result's fields on top of its
    # base-stage fields (``{**base_extra, "hamming_distance": dist}``), so a
    # BM25 → rerank result still carries its original lexical "score"
    # alongside the new rerank field. Most eval tools (trec_eval,
    # pytrec_eval, ir_measures, ...) rank purely by the written SCORE column
    # and ignore row/rank order, so picking the stale "score" here would
    # silently drop the rerank stage from evaluation while still *looking*
    # reranked in the RANK column.
    _SCORE_FIELDS = (
        ("rrf_score", False),
        ("cosine_similarity", False),
        ("int8_similarity", False),
        ("hamming_distance", True),
        ("score", False),
    )

    def write_trec(
        self,
        path: "str | Path",
        tag: str = "run",
        top_k: "int | None" = None,
    ) -> None:
        """Write this run to *path* in the standard 6-column TREC format:
        ``QID Q0 DOCID RANK SCORE TAG``."""
        path = Path(path)
        with path.open("w", encoding="utf-8") as f:
            for qid, results in self.items():
                rows = results[:top_k] if top_k is not None else results
                n = len(rows)
                for rank, result in enumerate(rows, start=1):
                    score = self._score(result, rank, n)
                    f.write(f"{qid} Q0 {result['id']} {rank} {score} {tag}\n")

    def to_dataframe(self):
        """Flatten this run into a ``pandas.DataFrame`` with one row per
        (query, result) pair — handy for `sklearn`/`pytrec_eval`-style
        analysis. Requires ``pandas``."""
        import pandas as pd

        rows = []
        for qid, results in self.items():
            for rank, result in enumerate(results, start=1):
                rows.append({"query_id": qid, "rank": rank, **result})
        return pd.DataFrame(rows)

    @classmethod
    def _score(cls, result: SearchResult, fallback_rank: int, fallback_size: int) -> float:
        for field, negate in cls._SCORE_FIELDS:
            value = result.get(field)
            if value is not None:
                return -value if negate else value
        # No recognized score field — synthesize one that preserves the
        # existing (best-first) ordering.
        return float(fallback_size - fallback_rank + 1)


# ===========================================================================
# Retrieval models — pluggable, registered via Index.add_model()
# ===========================================================================

class SentenceEmbedding:
    """Dense-retrieval model backed by a ``sentence-transformers`` model.

    Pass an instance to :meth:`Index.add_model` to enable
    ``mode="semantic"``/``mode="hybrid"`` search and on-the-fly embedding
    during :meth:`Index.index_documents`/:meth:`Index.index_queries`.

    This is the extension point for future retrieval families: a
    ``ColbertModel`` or ``SpladeModel`` would implement the same
    ``encode_documents``/``encode_queries`` interface and drop in via
    ``add_model()`` without any change to ``Index``.
    """

    def __init__(
        self,
        model_name: str = "mixedbread-ai/mxbai-embed-large-v1",
        truncate_dim: "int | None" = 512,
        query_prompt: str = "Represent this query for searching relevant documents: {query}",
        *,
        device: "str | None" = None,
        backend: "str | None" = None,
        revision: "str | None" = None,
        model_kwargs: "dict | None" = None,
        batch_size: "int | None" = None,
        max_seq_length: "int | None" = None,
    ):
        if batch_size is not None and batch_size < 1:
            raise ValueError("Encoder batch_size must be positive")
        if max_seq_length is not None and max_seq_length < 1:
            raise ValueError("max_seq_length must be positive")
        options = dict(device=device, backend=backend, revision=revision, model_kwargs=model_kwargs)
        self._load_options = {k: v for k, v in options.items() if v is not None}
        self._encode_options = {} if batch_size is None else {"batch_size": batch_size}
        self._max_seq_length = max_seq_length
        self._model_name = model_name
        self._truncate_dim = truncate_dim
        self._query_prompt = query_prompt
        self._model = None  # lazily loaded

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self._model_name, truncate_dim=self._truncate_dim, **self._load_options)
            if self._max_seq_length is not None:
                model.max_seq_length = self._max_seq_length
            self._model = model
        return self._model

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), **self._encode_options), dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        prompted = [self._query_prompt.format(query=t) for t in texts]
        return np.asarray(self.model.encode(prompted, **self._encode_options), dtype=np.float32)


# ===========================================================================
# Read-only mapping views over the `documents` / `queries` tables
# ===========================================================================

def _json_decoder():
    try:
        import msgspec
    except ImportError:
        return json.loads

    def loads(payload):
        if not isinstance(payload, str):
            # json.loads detects the encoding of BLOBs and checks custom text factory types.
            return json.loads(payload)
        try:
            return msgspec.json.decode(payload)
        except (msgspec.DecodeError, UnicodeError, RecursionError):
            # Preserve Python JSON extensions, accepted encodings, and parse errors.
            return json.loads(payload)

    return loads


class _PayloadTable(Mapping):
    """Read-only ``{id: payload_dict}`` view over a ``(id, payload)`` table."""

    def __init__(self, conn: sqlite3.Connection, table: str, decode):
        self._decode = decode
        self._conn = conn
        self._table = table

    def __getitem__(self, item_id: str) -> dict:
        cur = self._conn.execute(
            f"SELECT payload FROM {self._table} WHERE id = ?", (str(item_id),)
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(item_id)
        return self._decode(row[0])

    def __iter__(self) -> Iterator[str]:
        cur = self._conn.execute(f"SELECT id FROM {self._table}")
        for (item_id,) in cur:
            yield item_id

    def __len__(self) -> int:
        return self._conn.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0]

    def __repr__(self) -> str:
        return f"<{self._table}: {len(self)} items>"


class _EmbeddingTable(Mapping):
    """Read-only ``{id: np.ndarray}`` view over a precision's
    embedding table, joined back to its parent ``documents``/``queries``
    table by rowid.

    *precision* is ``"binary"`` (packed bits, ``np.uint8``), ``"int8"``
    (``np.int8``), or ``"float"`` (full-precision, ``np.float32``). If the
    underlying table hasn't been created yet (nothing has been
    indexed at that precision), this behaves as an empty mapping rather
    than raising.
    """

    def __init__(self, conn: sqlite3.Connection, collection: str, precision: str):
        self._conn = conn
        self._collection = collection
        self._precision = precision
        self._vec_table = f"vec_{collection}_{precision}"
        self._dtype = _NUMPY_DTYPE[precision]

    def _exists(self) -> bool:
        return self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (self._vec_table,)
        ).fetchone() is not None

    def _get_blob(self, item_id: str) -> "bytes | None":
        if not self._exists():
            return None
        cur = self._conn.execute(
            f"""
            SELECT v.embedding FROM {self._vec_table} v
            JOIN {self._collection} d ON d.rowid = v.rowid
            WHERE d.id = ?
            """,
            (str(item_id),),
        )
        row = cur.fetchone()
        return row[0] if row is not None else None

    def __getitem__(self, item_id: str) -> np.ndarray:
        blob = self._get_blob(item_id)
        if blob is None:
            raise KeyError(item_id)
        return np.frombuffer(blob, dtype=self._dtype)

    def __iter__(self) -> Iterator[str]:
        if not self._exists():
            return
        cur = self._conn.execute(
            f"SELECT d.id FROM {self._collection} d JOIN {self._vec_table} v ON d.rowid = v.rowid"
        )
        for (item_id,) in cur:
            yield item_id

    def __len__(self) -> int:
        if not self._exists():
            return 0
        return self._conn.execute(
            f"SELECT COUNT(*) FROM {self._collection} d JOIN {self._vec_table} v ON d.rowid = v.rowid"
        ).fetchone()[0]

    def __repr__(self) -> str:
        return f"<{self._vec_table}: {len(self)} items>"


# ===========================================================================
# Source normalization — accept a path or any iterable of dict-like rows,
# so the caller never has to name a storage format.
# ===========================================================================

def _rows_from(source: "str | Path | Iterable[dict]", decode) -> Iterator[dict]:
    """Yield dict rows from *source*.

    *source* may be a path to a UTF-8 JSONL file, or any iterable of
    dict-like rows — a list of dicts, a generator, a HuggingFace
    ``Dataset``/streaming dataset (both iterate as dict rows already), a
    pandas DataFrame (its columns supply the field names), and so on. The format is
    inferred from the object itself rather than from which method was
    called.
    """
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8") as lines:
            yield from (decode(line) for line in lines if line.strip())
        return
    if hasattr(source, "columns") and callable(getattr(source, "itertuples", None)):
        columns = list(source.columns)
        if len(set(columns)) != len(columns):
            raise ValueError("DataFrame input must have unique column names")
        for values in source.itertuples(index=False, name=None):
            yield dict(zip(columns, values))
        return
    if isinstance(source, Iterable):
        yield from source
        return
    raise TypeError(
        f"Unsupported source: {source!r}. Pass a path to a JSONL file or an "
        "iterable of dict-like rows."
    )


def _index_records(rows, id_field, text_field, embedding_field, is_query):
    for row in rows:
        if id_field not in row:
            raise KeyError(f"Missing id field: {id_field!r}")
        if not is_query and text_field not in row:
            raise KeyError(f"Missing text field: {text_field!r}")
        text = row.get(text_field)
        if text is not None or not is_query:
            text = str(text)
        payload = dict(row)
        vector = payload.pop(embedding_field, None)
        yield str(row[id_field]), (json.dumps(payload, ensure_ascii=False), text, vector)


# ===========================================================================
# Index
# ===========================================================================

_SNAPSHOT_ID = 0x53435253  # SQLite application_id for a published ScryDB snapshot (SCRS).


class Index:
    """A document + query store supporting lexical (FTS5/BM25) and, once a
    model is attached, dense/hybrid search.

    Dense search supports binary Hamming distance, int8 cosine similarity
    and float cosine similarity.

    Open with :meth:`Index.open`; it doubles as a context manager::

        with Index.open("idx.db") as index:
            index.add_model(SentenceEmbedding())
            index.index_documents("corpus.jsonl", id_field="docid", text_field="text")
            results = index.search("...", mode="hybrid", rerank=True)
    """

    _decode_payload = staticmethod(_json_decoder())

    def __init__(self, db_path: "str | Path" = "idx.db", vec_ext_path: "str | None" = "auto"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        try:
            self._configure(vec_ext_path)
            self._create_tables()
        except BaseException:
            self.conn.close()
            raise

    def _configure(self, vec_ext_path):
        self._model: "SentenceEmbedding | None" = None
        self._vec_ext_path = vec_ext_path
        self._native = False
        self._committed_read = False
        self._live_floats = _storage.LiveFloats()
        if vec_ext_path is not None:
            self._load_vec_extension(vec_ext_path)
            if self._table_exists("scry_vectors") or (vec_ext_path == "auto" and not self._table_exists("documents")):
                self._enable_vectors()

    def _enable_vectors(self):
        _storage.enable(self.conn)
        self._native = True

    @classmethod
    def open(cls, db_path: "str | Path" = "idx.db", vec_ext_path: "str | None" = "auto", *, fast_json=True) -> "Index":
        """Open (creating if needed) an index at *db_path*. Mirrors
        ``sqlite3.connect``/``pathlib.Path.open``: the one obvious entry
        point.

        Set *fast_json* to False to use the standard JSON decoder for this reader.

        *vec_ext_path* controls the ``sqlite-vec`` extension used for
        binary/int8/float vector search:

        - ``"auto"`` (default) -- load the copy of the extension bundled
          inside the installed ``sqlite-vec`` pip package
          (``sqlite_vec.loadable_path()``), prebuilt for the current
          platform. No compiler needed.
        - an explicit path -- load that build of the extension instead
          (e.g. a custom/newer ``vec0`` build).
        - ``None`` -- skip loading it; semantic/hybrid search and rerank
          are unavailable, but lexical (BM25) search still works.
        """
        index = cls(db_path=db_path, vec_ext_path=vec_ext_path)
        if not fast_json:
            index._decode_payload = json.loads
        return index

    def migrate(self, destination):
        """Write an independent, writable copy in the current vector format."""
        if self.conn.in_transaction or self._is_snapshot():
            raise ValueError("Migrate a committed live index")
        target = Path(destination).absolute()
        if target.exists():
            raise FileExistsError(target)
        with TemporaryDirectory(dir=target.parent) as tmp:
            copy = Path(tmp) / "index.sqlite"
            with self._backup(copy, self._vec_ext_path or "auto") as result:
                result._upgrade_vectors()
            os.link(copy, target)

    @contextmanager
    def _backup(self, path, extension):
        with closing(sqlite3.connect(path)) as db:
            self.conn.backup(db)
        with Index.open(path, vec_ext_path=extension) as copy:
            copy.conn.execute("PRAGMA journal_mode=DELETE")
            yield copy

    def _upgrade_vectors(self):
        if not self._native:
            self._enable_vectors()
        with _savepoint(self.conn):
            for collection in ("documents", "queries"):
                for precision in ("binary", "int8", "float"):
                    table = f"vec_{collection}_{precision}"
                    self._convert_vector_table(table, precision)

    def _convert_vector_table(self, table, precision):
        if table == "vec_documents_binary" or not self._table_exists(table):
            return
        if self._dimension(table) is not None:
            return
        sql, = self.conn.execute("SELECT sql FROM sqlite_master WHERE name=?", (table,)).fetchone()
        dim = int(re.search(r"\[(\d+)\]", sql)[1])
        if precision != "binary" and self._undefined_cosine(table, precision):
            return
        _storage.copy_table(self.conn, table, lambda: _storage.create(self.conn, table, precision, dim))

    def __enter__(self) -> "Index":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Index({self.db_path!r}, documents={len(self.documents)}, queries={len(self.queries)})"

    # -- configuration -------------------------------------------------

    def add_model(self, model: SentenceEmbedding) -> "Index":
        """Register a retrieval model, enabling ``mode="semantic"``/
        ``mode="hybrid"`` search and on-the-fly embedding during indexing.
        Returns ``self`` so it can be chained onto :meth:`open`."""
        self._model = model
        return self

    # -- collections -----------------------------------------------------

    @property
    def documents(self) -> _PayloadTable:
        """Read-only mapping ``{doc_id: document_dict}``."""
        return _PayloadTable(self.conn, "documents", self._decode_payload)

    @property
    def queries(self) -> _PayloadTable:
        """Read-only mapping ``{query_id: query_dict}``."""
        return _PayloadTable(self.conn, "queries", self._decode_payload)

    @property
    def document_embeddings(self) -> _EmbeddingTable:
        """Read-only mapping ``{doc_id: float32 ndarray}`` of full-precision
        document embeddings (requires ``store_full_embeddings=True``)."""
        return _EmbeddingTable(self.conn, "documents", "float")

    @property
    def document_embeddings_binary(self) -> _EmbeddingTable:
        """Read-only mapping ``{doc_id: uint8 ndarray}`` of binary-quantized
        (packed-bit) document embeddings."""
        return _EmbeddingTable(self.conn, "documents", "binary")

    @property
    def document_embeddings_int8(self) -> _EmbeddingTable:
        """Read-only mapping ``{doc_id: int8 ndarray}`` of int8-quantized
        document embeddings (requires ``store_int8_embeddings=True``)."""
        return _EmbeddingTable(self.conn, "documents", "int8")

    @property
    def query_embeddings(self) -> _EmbeddingTable:
        """Read-only mapping ``{query_id: float32 ndarray}`` of full-precision
        query embeddings (requires ``store_full_embeddings=True``)."""
        return _EmbeddingTable(self.conn, "queries", "float")

    @property
    def query_embeddings_binary(self) -> _EmbeddingTable:
        """Read-only mapping ``{query_id: uint8 ndarray}`` of binary-quantized
        (packed-bit) query embeddings."""
        return _EmbeddingTable(self.conn, "queries", "binary")

    @property
    def query_embeddings_int8(self) -> _EmbeddingTable:
        """Read-only mapping ``{query_id: int8 ndarray}`` of int8-quantized
        query embeddings (requires ``store_int8_embeddings=True``)."""
        return _EmbeddingTable(self.conn, "queries", "int8")

    # -- indexing ----------------------------------------------------------

    def index_documents(
        self,
        source: "str | Path | Iterable[dict]",
        id_field: str = "id",
        text_field: str = "text",
        embedding_field: str = "emb",
        batch_size: int = 1000,
        limit: "int | None" = None,
        store_full_embeddings: bool = True,
        store_int8_embeddings: bool = False,
    ) -> None:
        """Index documents for lexical (and, if applicable, dense) search.

        *source* is a JSONL path or any iterable of dict-like rows (see
        :func:`_rows_from`) — the caller never names the storage format.

        Per row, dense indexing happens automatically when either:

        - the row already has an ``embedding_field`` (default ``"emb"``)
          — that vector is stored as-is, no model is called, so
          precomputed embeddings (e.g. shipped with a benchmark dataset)
          are used verbatim; or
        - a model has been registered via :meth:`add_model` — the row's
          ``text_field`` is encoded on the fly.

        If neither applies, only the lexical (BM25) index is built for
        that row. Binary-quantized embeddings are always stored whenever a
        vector is available; *store_full_embeddings*/*store_int8_embeddings*
        additionally store full-precision/int8-quantized copies (all
        quantization happens inside SQLite via ``sqlite-vec``). An upsert
        replaces the entire record. Old vector precisions omitted from the
        replacement are removed. Each batch commits atomically.
        """
        self._index_rows(
            _rows_from(source, self._decode_payload),
            table="documents",
            id_field=id_field,
            text_field=text_field,
            embedding_field=embedding_field,
            batch_size=batch_size,
            limit=limit,
            store_full_embeddings=store_full_embeddings,
            store_int8_embeddings=store_int8_embeddings,
        )

    def index_queries(
        self,
        source: "str | Path | Iterable[dict]",
        id_field: str = "id",
        text_field: str = "text",
        embedding_field: str = "emb",
        batch_size: int = 1000,
        limit: "int | None" = None,
        store_full_embeddings: bool = True,
        store_int8_embeddings: bool = False,
    ) -> None:
        """Index test queries, mirroring :meth:`index_documents`.

        Storing a query's own precomputed embedding (rather than
        re-encoding its text locally) matters for reproducing published
        results, since it guarantees the query vector came from the exact
        same model/pipeline that produced the corpus embeddings — this
        happens automatically whenever rows carry ``embedding_field``.
        """
        self._index_rows(
            _rows_from(source, self._decode_payload),
            table="queries",
            id_field=id_field,
            text_field=text_field,
            embedding_field=embedding_field,
            batch_size=batch_size,
            limit=limit,
            store_full_embeddings=store_full_embeddings,
            store_int8_embeddings=store_int8_embeddings,
        )

    def optimize_fts(self) -> None:
        """Merge FTS5 index segments after bulk edits. Run on a writable index."""
        with _savepoint(self.conn):
            self.conn.execute("INSERT INTO documents_fts(documents_fts) VALUES ('optimize')")

    def update_metadata(self, updates: Mapping, *, id_field="id", text_field="text", embedding_field="emb") -> None:
        """Patch top-level document fields in one transaction, preserving indexed text and vectors.

        Map each existing document ID to its metadata changes. Supply the same field
        names used for indexing. A missing document or invalid patch rolls back the batch.
        """
        protected = {id_field, text_field, embedding_field}
        with _savepoint(self.conn):
            for doc_id, patch in updates.items():
                if not isinstance(patch, Mapping) or protected.intersection(patch):
                    raise ValueError("A metadata patch must be a mapping of non-indexed fields")
                doc_id = str(doc_id)
                payload = self.documents[doc_id]
                if str(payload[id_field]) != doc_id or text_field not in payload:
                    raise ValueError("Supply the ID and text fields used to index this document")
                payload.update(patch)
                self.conn.execute("UPDATE documents SET payload=? WHERE id=?",
                                  (json.dumps(payload, ensure_ascii=False), doc_id))

    def _index_rows(
        self,
        rows: Iterator[dict],
        *,
        table: str,
        id_field: str,
        text_field: str,
        embedding_field: str,
        batch_size: int,
        limit: "int | None",
        store_full_embeddings: bool,
        store_int8_embeddings: bool,
    ) -> None:
        precisions = ["binary"]
        if store_int8_embeddings:
            precisions.append("int8")
        if store_full_embeddings:
            precisions.append("float")

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if limit is not None:
            rows = islice(rows, max(0, limit))

        progress = tqdm(rows, desc=f"Indexing {table}", unit="rows", unit_scale=True, total=limit)
        with progress:
            records = _index_records(progress, id_field, text_field, embedding_field, table == "queries")
            # Repeated IDs take their last payload, text and vector in this batch.
            while batch := dict(islice(records, batch_size)):
                self._write_batch(table, batch, precisions, text_field)

    def _write_batch(self, table, batch, precisions, text_field):
        payloads, texts, embeddings, pending = [], [], [], []
        for item_id, (payload, text, vector) in batch.items():
            payloads.append((item_id, payload))
            if table == "documents":
                texts.append((item_id, text))
            if vector is not None:
                embeddings.append((item_id, np.asarray(vector, dtype=np.float32)))
            elif self._model is not None and text is not None:
                pending.append((item_id, text))
        if pending:
            self._encode_and_append(pending, embeddings, table == "queries")
        with self.conn:
            id_rowids = self._flush_payloads(table, payloads, texts)
            if table == "queries":
                self._store_query_text_field(text_field, batch)
            self._flush_vec_embeddings(table, id_rowids, embeddings, precisions)

    def _encode_and_append(self, pending, emb_batch, is_query) -> None:
        texts = [text for _, text in pending]
        vectors = self._model.encode_queries(texts) if is_query else self._model.encode_documents(texts)
        if len(vectors) != len(pending):
            raise ValueError("Encoder returned a different number of vectors than input texts")
        for (item_id, _), vec in zip(pending, vectors):
            emb_batch.append((item_id, np.asarray(vec, dtype=np.float32)))

    # -- interactive search --------------------------------------------------

    @_read_transaction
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
        bm25_b: "float | None" = None,
        bm25_k1: "float | None" = None,
        *,
        bm25_text_weight: "float | None" = None,
        query_embedding=None,
    ) -> list[SearchResult]:
        """Run one query, return a ranked list of :class:`SearchResult`.

        Parameters
        ----------
        mode:
            ``"lexical"`` (default, BM25 over FTS5), ``"semantic"``
            (vector search at *precision*, requires :meth:`add_model` or
            precomputed embeddings), or ``"hybrid"`` (Reciprocal Rank
            Fusion of both).
        precision:
            Which vector representation ``mode="semantic"``/the semantic
            side of ``mode="hybrid"`` searches with: ``"binary"``
            (default -- 1 bit/dim, Hamming distance), ``"int8"`` (1
            byte/dim, cosine), or ``"float"`` (full precision, cosine).
            Legacy aliases ``"hamming"``/``"cosine"`` are also accepted.
            Ignored when ``mode="lexical"``.
        rerank:
            Adds a second-stage rerank over the top *rerank_depth*
            candidates from ``mode``. ``False`` (default) -- no rerank.
            Otherwise one of ``"binary"``, ``"int8"``, ``"float"`` (or the
            legacy ``"hamming"``/``"cosine"`` aliases, or ``True`` as a
            synonym for ``"float"``), which reranks the candidates by
            vector search at that precision. With ``mode="semantic"``,
            *rerank* must differ from *precision* (e.g.
            ``precision="binary", rerank="float"`` for Binary >>
            Float/Cosine). With ``mode="hybrid"``, *rerank* applies to the
            semantic side before fusion.
        query_embedding:
            Optional float vector from the document encoder's retrieval space.
            It supplies both dense stages and takes precedence over the attached model.
            For a vector-only semantic search, pass an empty string as the query.
        raw:
            ``mode="lexical"`` only. If ``True``, *query* is passed to
            FTS5's ``MATCH`` unmodified (advanced syntax the caller wrote
            themselves). If ``False`` (default), it is sanitized and its
            terms OR-joined, which is safe for arbitrary natural-language
            input (e.g. a trailing "?" no longer raises a syntax error).
        bm25_text_weight:
            FTS5 weight for the indexed text column (default 0.9). FTS5 fixes its
            BM25 constants at k1=1.2 and b=0.75. The old bm25_b and bm25_k1
            arguments are deprecated. Only bm25_k1 ever weighted indexed text.
        """
        text_weight = self._bm25_text_weight(bm25_text_weight, bm25_b, bm25_k1)
        rerank_with = self._normalize_rerank(rerank)
        vectors = _supplied_vectors(query_embedding, mode, rerank_with)
        if mode == "lexical":
            base_limit = rerank_depth if rerank_with else top_k
            ranked = self._lexical_rank(query, limit=base_limit, text_weight=text_weight, raw=raw)
            if rerank_with:
                ranked = self._rerank_vec(ranked, rerank_with, limit=top_k, query_text=query, vectors=vectors)
        elif mode == "semantic":
            ranked = self._semantic_rank(
                query_text=query,
                vectors=vectors,
                limit=top_k,
                precision=_normalize_precision(precision),
                rerank=rerank_with,
                rerank_depth=rerank_depth,
            )
        elif mode == "hybrid":
            lexical = self._lexical_rank(query, limit=candidate_limit, text_weight=text_weight)
            semantic = self._semantic_rank(
                query_text=query,
                vectors=vectors,
                limit=candidate_limit,
                precision=_normalize_precision(precision),
                rerank=rerank_with,
                rerank_depth=rerank_depth,
            )
            ranked = self._reciprocal_rank_fusion(lexical, semantic, rrf_k)
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'lexical', 'semantic', or 'hybrid'.")
        return self._materialize(ranked, top_k)

    # -- batch evaluation --------------------------------------------------

    @_read_transaction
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
        bm25_b: "float | None" = None,
        bm25_k1: "float | None" = None,
        *,
        bm25_text_weight: "float | None" = None,
        include_documents: bool = True,
    ) -> Run:
        """Run many stored queries, return a :class:`Run`.

        Same ``mode``/``precision``/``rerank``/``raw``/``bm25_text_weight``
        vocabulary as :meth:`search`, but driven by stored query ids
        instead of a literal query string.

        Parameters
        ----------
        include_documents:
            Set to False to return IDs, scores and ranks for evaluation without loading document payloads.
        queries:
            ``None`` (default) evaluates every query in :attr:`queries` —
            the common case for producing a TREC run. Otherwise a single
            id or a list of ids.

        For each query, a precomputed embedding stored via
        :meth:`index_queries` is preferred over re-encoding the query's
        text with the attached model, guaranteeing the same vector used
        when the run was originally built.
        """
        text_weight = self._bm25_text_weight(bm25_text_weight, bm25_b, bm25_k1)
        rerank_with = self._normalize_rerank(rerank)
        precision_n = _normalize_precision(precision)
        ids = self._resolve_query_ids(queries)
        run = Run()
        desc = f"batch_search(mode={mode!r}, rerank={rerank_with!r})"
        dense_options = dict(precision=precision_n, rerank=rerank_with, rerank_depth=rerank_depth)
        precisions = {precision_n, rerank_with} - {None}
        inputs = self._batch_query_inputs(ids, precisions if mode in ("semantic", "hybrid") else set())
        inputs = tqdm(inputs, total=len(ids), desc=desc, unit="queries")
        if mode == "semantic":
            return self._semantic_batch(inputs, top_k, include_documents, dense_options)
        for query_id, query_text, vectors in inputs:
            if mode == "lexical":
                if query_text is None:
                    raise ValueError(f"Query {query_id!r} has no stored query text for mode='lexical'.")
                base_limit = rerank_depth if rerank_with else top_k
                ranked = self._lexical_rank(query_text, limit=base_limit, text_weight=text_weight, raw=raw)
                if rerank_with:
                    ranked = self._rerank_vec(
                        ranked, rerank_with, limit=top_k, query_text=query_text, query_id=query_id
                    )
            elif mode == "hybrid":
                if query_text is None:
                    raise ValueError(
                        f"Query {query_id!r} has no stored query text for mode='hybrid' (lexical stage)."
                    )
                lexical = self._lexical_rank(query_text, limit=candidate_limit, text_weight=text_weight)
                semantic = self._semantic_rank(
                    vectors=vectors, limit=candidate_limit, **dense_options
                )
                ranked = self._reciprocal_rank_fusion(lexical, semantic, rrf_k)
            else:
                raise ValueError(f"Unknown mode {mode!r}; expected 'lexical', 'semantic', or 'hybrid'.")

            run[query_id] = self._materialize(ranked, top_k, include_documents=include_documents)
        return run

    def _semantic_batch(self, inputs, k, documents, options):
        if (options["precision"], options["rerank"], self._committed_read) == ("float", None, True):
            dim = self._dimension("vec_documents_float")
            if dim is not None:
                return self._float_batch(inputs, k, dim, documents)
        run = Run()
        for qid, _, vectors in inputs:
            ranked = self._semantic_rank(vectors=vectors, limit=k, **options)
            run[qid] = self._materialize(ranked, k, include_documents=documents)
        return run

    def _float_batch(self, inputs, k, dim, documents):
        run = Run()
        budget = workspace(self.conn)
        count = max(1, budget // (dim * 12 + 16 * max(1, k)))
        inputs = iter(inputs)
        while batch := list(islice(inputs, count)):
            blobs = [v["float"] for _, _, v in batch]
            for blob in blobs:
                self._check_scan(blob, "float", dim, k)
            queries = np.frombuffer(b"".join(blobs), np.float32).reshape(len(blobs), dim)
            if k and self._regular_queries(queries):
                keys = self._float_keys(queries, dim, k)
                rankings = (self._float_rank(ids, blob, k) for ids, blob in zip(keys, blobs))
            else:
                rankings = (self._vec_search("float", v, k) for _, _, v in batch)
            for (qid, _, _), ranked in zip(batch, rankings):
                run[qid] = self._materialize(ranked, k, include_documents=documents)
        return run

    def _has_query_text_field(self) -> bool:
        return any(row[1] == "text_field" for row in self.conn.execute("PRAGMA table_info(queries)"))

    def _store_query_text_field(self, field, ids):
        if not self._has_query_text_field():
            if field == "text":
                return
            self.conn.execute("ALTER TABLE queries ADD COLUMN text_field TEXT NOT NULL DEFAULT 'text'")
        self.conn.executemany("UPDATE queries SET text_field=? WHERE id=?", ((field, qid) for qid in ids))

    def _stored_query_text(self, query_id: str, has_field_column: bool):
        # Old database files have only id and payload. Reading them never needs
        # a schema write. Custom field names can differ between query rows.
        column = "text_field" if has_field_column else "'text'"
        row = self.conn.execute(f"SELECT payload, {column} FROM queries WHERE id=?", (query_id,)).fetchone()
        return self._decode_payload(row[0]).get(row[1]) if row else None

    def _resolve_query_ids(self, queries: "str | list[str] | None") -> list[str]:
        if queries is None:
            return list(self.queries)
        if isinstance(queries, str):
            return [queries]
        return [str(q) for q in queries]

    # -- text extras: snippets / highlighting -------------------------------

    def snippet(
        self,
        query: str,
        column: int = -1,
        pre: str = "<b>",
        post: str = "</b>",
        ellipsis: str = "...",
        max_tokens: int = 30,
        limit: int = 20,
    ) -> list[SearchResult]:
        """Short fragments of matching documents with match markup, via
        SQLite's ``snippet()``."""
        max_tokens = max(1, min(int(max_tokens), 64))
        q = _as_or_query(query)
        if not q:
            return []
        cur = self.conn.execute(
            """
            SELECT d.id, d.payload, snippet(documents_fts, ?, ?, ?, ?, ?) AS snippet_text
            FROM documents_fts JOIN documents d ON d.id = documents_fts.id
            WHERE documents_fts MATCH ? LIMIT ?
            """,
            (column, pre, post, ellipsis, max_tokens, q, limit),
        )
        return [
            SearchResult(id=doc_id, snippet=snippet_text, document=self._decode_payload(payload))
            for doc_id, payload, snippet_text in cur.fetchall()
        ]

    def highlight(
        self,
        query: str,
        column: int = 1,
        pre: str = "<b>",
        post: str = "</b>",
        limit: int = 20,
    ) -> list[SearchResult]:
        """Full text with match markup. FTS column 1 contains the document
        text; column 0 contains its unindexed ID."""
        q = _as_or_query(query)
        if not q:
            return []
        cur = self.conn.execute(
            """
            SELECT d.id, d.payload, highlight(documents_fts, ?, ?, ?) AS highlighted_text
            FROM documents_fts JOIN documents d ON d.id = documents_fts.id
            WHERE documents_fts MATCH ? LIMIT ?
            """,
            (column, pre, post, q, limit),
        )
        return [
            SearchResult(id=doc_id, highlight=highlighted_text, document=self._decode_payload(payload))
            for doc_id, payload, highlighted_text in cur.fetchall()
        ]

    # -- ranking internals ---------------------------------------------------
    # Each of these returns an ordered (best-first) list of
    # (item_id, extra_fields_dict) pairs. Keeping the "who matched, with what
    # score" step separate from "attach the document payload" (_materialize)
    # is what lets `search`, `batch_search`, and the hybrid fusion stage all
    # share the same building blocks instead of three near-duplicate methods.

    @staticmethod
    def _bm25_text_weight(weight, legacy_b, legacy_k1) -> float:
        if legacy_b is not None or legacy_k1 is not None:
            warnings.warn(
                "bm25_b and bm25_k1 are deprecated. FTS5 fixes b and k1. Use "
                "bm25_text_weight for the indexed text column.",
                DeprecationWarning, stacklevel=3,
            )
        if legacy_k1 is None:
            return 0.9 if weight is None else float(weight)
        if weight is not None:
            raise ValueError("Specify only one of bm25_text_weight and bm25_k1")
        return float(legacy_k1)

    def _lexical_rank(self, query: str, limit: int, text_weight: float = 0.9, raw: bool = False):
        q = query if raw else _as_or_query(query)
        if not q:
            return []
        cur = self.conn.execute(
            """
            SELECT id, bm25(documents_fts, 0.0, ?) AS score
            FROM documents_fts WHERE documents_fts MATCH ?
            ORDER BY score LIMIT ?
            """,
            (text_weight, q, limit),
        )
        # FTS5's bm25() is lower-is-better; negate so "higher is better"
        # holds for every ranker's score, matching cosine/rrf.
        return [(doc_id, {"score": -score}) for doc_id, score in cur.fetchall()]

    def _semantic_rank(
        self,
        query_text: "str | None" = None,
        limit: int = 50,
        precision: str = "binary",
        rerank: "str | None" = None,
        rerank_depth: int = 200,
        vectors=None,
    ):
        if rerank == precision:
            raise ValueError(
                f"mode='semantic' is already {precision!r}-ranked; rerank={rerank!r} would "
                "be a no-op. Use a different precision, e.g. rerank='float' for Binary >> "
                "Float/Cosine."
            )
        first_stage_limit = rerank_depth if rerank else limit
        if vectors is None:
            required = {precision, rerank} if rerank else {precision}
            vectors, = self._query_vectors([(None, query_text)], required)
        base_ranked = self._vec_search(precision, vectors, first_stage_limit)
        if not rerank:
            return base_ranked
        return self._rerank_vec(base_ranked, rerank, limit=limit, vectors=vectors)

    @staticmethod
    def _normalize_rerank(rerank: "bool | str | None") -> "str | None":
        """Normalize the public ``rerank=`` argument (``False`` / ``None``
        / ``True`` / ``"binary"`` / ``"int8"`` / ``"float"``, plus the
        legacy ``"hamming"``/``"cosine"`` aliases) to ``None`` or one of
        ``"binary"``/``"int8"``/``"float"``. ``True`` is kept as a
        backward-compatible synonym for ``"float"`` (the only rerank
        previously supported)."""
        if rerank is False or rerank is None:
            return None
        if rerank is True:
            return "float"
        return _normalize_precision(rerank)

    def _rerank_vec(
        self,
        base_ranked,
        rerank_with: str,
        limit: int,
        vectors=None,
        query_text: "str | None" = None,
        query_id: "str | None" = None,
    ):
        """Second-stage rerank of an ordered (doc_id, extra) list — the
        shared machinery behind BM25 >> Binary, BM25 >> Int8, BM25 >>
        Float/Cosine, and e.g. Binary >> Float/Cosine. *rerank_with*
        selects the vec0 precision used. The caller supplies the first-stage
        candidate pool and *limit* caps the final ranking."""
        if not base_ranked:
            return []
        base_extra = dict(base_ranked)
        if vectors is None:
            vectors, = self._query_vectors([(query_id, query_text)], {rerank_with})
        reranked = self._vec_search(rerank_with, vectors, limit, list(base_extra))
        return [(doc_id, {**base_extra[doc_id], **extra}) for doc_id, extra in reranked]

    def _reciprocal_rank_fusion(self, lexical, semantic, rrf_k: int):
        lexical_ranks = {doc_id: i + 1 for i, (doc_id, _) in enumerate(lexical)}
        semantic_ranks = {doc_id: i + 1 for i, (doc_id, _) in enumerate(semantic)}
        lexical_extra = dict(lexical)
        semantic_extra = dict(semantic)

        scores: dict[str, float] = {}
        for ranks in (lexical_ranks, semantic_ranks):
            for doc_id, rank in ranks.items():
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        # Break ties at the cutoff by external document ID.
        ranked_ids = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
        return [
            (
                doc_id,
                {
                    "rrf_score": scores[doc_id],
                    "lexical_rank": lexical_ranks.get(doc_id),
                    "semantic_rank": semantic_ranks.get(doc_id),
                    **lexical_extra.get(doc_id, {}),
                    **semantic_extra.get(doc_id, {}),
                },
            )
            for doc_id in ranked_ids
        ]

    def _materialize(self, ranked, limit: int, *, include_documents=True) -> list[SearchResult]:
        hits = ranked[:limit]
        ids = [doc_id for doc_id, _ in hits]
        payloads = {}
        column = "payload" if include_documents else "NULL"
        # Older SQLite builds allow at most 999 bound variables in a statement.
        for start in range(0, len(ids), 900):
            group = ids[start:start + 900]
            placeholders = ",".join(["?"] * len(group))
            payloads.update(self.conn.execute(
                f"SELECT id, {column} FROM documents WHERE id IN ({placeholders})", group
            ))
        found = ((doc_id, extra) for doc_id, extra in hits if doc_id in payloads)
        if not include_documents:
            return [SearchResult(id=doc_id, **extra) for doc_id, extra in found]
        return [SearchResult(id=doc_id, document=self._decode_payload(payloads[doc_id]), **extra)
                for doc_id, extra in found]

    # -- sqlite-vec search internals ----------------------------------------

    def _stored_query_vectors(self, query_id, precisions):
        if query_id is None:
            return {}
        stored = {
            precision: _EmbeddingTable(self.conn, "queries", precision)._get_blob(query_id)
            for precision in precisions
        }
        if None in stored.values() and "float" not in stored:
            stored["float"] = self.query_embeddings._get_blob(query_id)
        return {p: blob for p, blob in stored.items() if blob is not None}

    def _query_vectors(self, queries, precisions):
        """Use indexed vectors first. Encode the remaining texts in one model call."""
        vectors = []
        missing = {}
        for pos, (query_id, text) in enumerate(queries):
            stored = self._stored_query_vectors(query_id, precisions)
            vectors.append(stored)
            if "float" in stored or precisions <= stored.keys():
                continue
            if text is None:
                raise ValueError(f"Query {query_id!r} has no compatible embedding or text to encode")
            if self._model is None:
                raise RuntimeError("No compatible query embedding. Attach a model or index a query vector.")
            missing[pos] = text

        if not missing:
            return vectors
        encoded = self._model.encode_queries(list(missing.values()))
        if len(encoded) != len(missing):
            raise ValueError("Encoder returned a different number of vectors than input queries")
        for pos, vector in zip(missing, encoded):
            vectors[pos]["float"] = np.asarray(vector, dtype=np.float32).tobytes()
        return vectors

    def _batch_query_inputs(self, ids, precisions):
        has_field_column = self._has_query_text_field()
        for offset in range(0, len(ids), 32):
            batch = [
                (qid, self._stored_query_text(qid, has_field_column))
                for qid in ids[offset:offset + 32]
            ]
            vectors = self._query_vectors(batch, precisions) if precisions else repeat(None)
            for (qid, text), query_vectors in zip(batch, vectors):
                yield qid, text, query_vectors

    def _vec_search(
        self,
        precision: str,
        vectors: dict,
        limit: int,
        candidate_ids: "list[str] | None" = None,
    ):
        """Return the best matches at the requested precision, with their scores."""
        table = f"vec_documents_{precision}"
        if not self._table_exists(table):
            if self.conn.execute("SELECT 1 FROM documents LIMIT 1").fetchone() is None:
                return []
            raise RuntimeError(
                f"The documents collection has no {precision} vector index. "
                "Index embeddings at the requested precision or choose an available precision."
            )

        source = precision if precision in vectors else "float"
        value = vectors[source]
        expr = _CAST_EXPR[precision] if source == precision else _QUANTIZE_EXPR[precision]
        if candidate_ids is not None:
            rows = self._score_candidates(table, precision, expr, value, candidate_ids, limit)
        elif (dim := self._dimension(table)) is not None:
            return self._native_search(precision, dim, value, expr, source, limit)
        else:
            rows = self.conn.execute(
                f"SELECT d.id, v.distance FROM {table} AS v CROSS JOIN documents AS d "
                f"WHERE v.embedding MATCH {expr} AND k = ? AND d.rowid = v.rowid ORDER BY v.distance",
                (value, limit),
            )
        return _ranked_distances(precision, rows)

    def _dimension(self, table):
        if not self._native:
            return None
        row = self.conn.execute("SELECT dim FROM scry_vectors WHERE name=?", (table,)).fetchone()
        return row[0] if row else None

    @staticmethod
    def _check_scan(value, precision, dim, k):
        if len(value) != _storage.byte_size(precision, dim):
            raise sqlite3.OperationalError(f"Dimension mismatch: expected {dim} components")
        if not 0 <= k <= 4096:
            raise sqlite3.OperationalError("k must be between 0 and 4096")

    @staticmethod
    def _regular_queries(queries):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            squared = np.einsum("ij,ij->i", queries, queries)
        return np.all(np.isfinite(squared) & (squared > 0))

    def _float_keys(self, queries, dim, k):
        return self._live_floats.candidates(self.conn, dim, queries, k)

    def _float_rank(self, keys, blob, k):
        rows = self._score_candidates("vec_documents_float", "float", _CAST_EXPR["float"], blob, keys, k,
                                      key="d.rowid")
        return _ranked_distances("float", rows)

    def _native_search(self, precision, dim, value, expr, source, limit):
        self._check_scan(value, source, dim, limit)
        if not limit:
            return []
        table = f"vec_documents_{precision}"
        if precision == "float" and self._committed_read:
            q = np.frombuffer(value, np.float32).reshape(1, dim)
            if self._regular_queries(q):
                keys, = self._float_keys(q, dim, limit)
                return self._float_rank(keys, value, limit)
        rows = self._scan_rows(table, precision, dim, value, expr, limit)
        return _ranked_distances(precision, rows)

    def _scan_rows(self, table, precision, dim, value, expr, limit):
        # An uncommitted table can disappear on rollback. Register native scans only for committed layouts.
        can_scan = self._committed_read and precision != "float"
        if can_scan and precision == "int8":
            can_scan, = self.conn.execute(f"SELECT vec_distance_cosine({expr},{expr}) IS NOT NULL",
                                          (value, value)).fetchone()
        if can_scan:
            return self._vector_scan(table, precision, dim, value, expr, limit)
        source, embedding = self._candidate_source(table, precision)
        dist = "vec_distance_hamming" if precision == "binary" else "vec_distance_cosine"
        return self.conn.execute(f"SELECT d.id,{dist}({embedding},{expr}) AS distance FROM {source} "
                                 "ORDER BY distance, d.id LIMIT ?", (value, limit))

    def _vector_scan(self, table, precision, dim, value, expr, limit):
        keys = _storage.scan(self.conn, table, precision, dim, value, expr, limit)
        return self._score_candidates(table, precision, expr, value, keys, limit, key="d.rowid")

    def _candidate_source(self, table, precision):
        # CROSS JOIN puts the document IDs first, giving vec0 a rowid point lookup.
        return (f"documents AS d CROSS JOIN {table} AS v ON v.rowid = d.rowid",
                _CAST_EXPR[precision].replace("?", "v.embedding"))

    def _score_candidates(self, table, precision, expr, value, candidate_ids, limit, key="d.id"):
        """Point-read shortlisted embeddings. Filtered vec0 KNN reads the full vector chunks."""
        if limit <= 0 or not candidate_ids:
            return []
        distance_fn = "vec_distance_hamming" if precision == "binary" else "vec_distance_cosine"
        source, embedding = self._candidate_source(table, precision)
        distances = []
        # Leave room for the query vector on SQLite builds with a 999-variable limit.
        for offset in range(0, len(candidate_ids), 900):
            batch = candidate_ids[offset:offset + 900]
            placeholders = ",".join(["?"] * len(batch))
            distances.extend(self.conn.execute(
                f"SELECT d.id, {distance_fn}({embedding}, {expr}) FROM {source} "
                f"WHERE {key} IN ({placeholders})",
                [value, *batch],
            ))
        return heapq.nsmallest(limit, distances, key=lambda hit: (hit[1], hit[0]))

    def _rowids_for_ids(self, collection: str, ids: "list[str]") -> "dict[str, int]":
        ids = [str(i) for i in ids]
        placeholders = ",".join("?" for _ in ids)
        cur = self.conn.execute(f"SELECT id, rowid FROM {collection} WHERE id IN ({placeholders})", ids)
        return {row[0]: row[1] for row in cur.fetchall()}

    def _table_exists(self, name: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone() is not None

    # -- storage internals -----------------------------------------------

    def _is_snapshot(self):
        app_id, = self.conn.execute("PRAGMA application_id").fetchone()
        return app_id == _SNAPSHOT_ID and self._table_exists("scry_snapshot_v1")

    def _create_tables(self) -> None:
        if self._is_snapshot():
            raise ValueError("Open this read-only generation with Snapshot.open(directory)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
            USING fts5(id UNINDEXED, text, tokenize='porter')
            """
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS queries (id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self.conn.commit()

    def _ensure_vec_table(self, table: str, precision: str, dim: int) -> None:
        """Lazily create the vector table for *table* (e.g.
        ``vec_documents_binary``) the first time a vector of that
        precision is indexed — the dimension isn't known until then. A
        no-op if the table already exists (its dimension was fixed by
        whichever call created it first)."""
        if self._table_exists(table):
            return
        if self._native and table != "vec_documents_binary":
            if not 1 <= dim <= 8192:
                raise sqlite3.OperationalError(f"Invalid vector dimension {dim}")
            _storage.create(self.conn, table, precision, dim)
            return
        coldef = _COLUMN_DEF[precision](dim)
        self.conn.execute(f"CREATE VIRTUAL TABLE {table} USING vec0({coldef})")

    def _undefined_cosine(self, table, precision, where="", params=()):
        value = _CAST_EXPR[precision].replace("?", "embedding")
        return self.conn.execute(f"SELECT 1 FROM {table} WHERE {where} "
                                 f"vec_distance_cosine({value},{value}) IS NULL LIMIT 1", params).fetchone()

    def _preserve_undefined(self, table, precision, marks, rowids):
        if table not in ("vec_documents_float", "vec_documents_int8") or self._dimension(table) is None:
            return
        if not self._undefined_cosine(table, precision, f"rowid IN ({marks}) AND", rowids):
            return
        # vec0 defines legacy ordering for undefined cosine distances.
        dim = self._dimension(table)
        self.conn.execute("DELETE FROM scry_vectors WHERE name=?", (table,))
        if table == "vec_documents_float":
            self.conn.execute("DROP TABLE scry_float_changes")
            self._live_floats.clear()
        col = _COLUMN_DEF[precision](dim)
        _storage.copy_table(self.conn, table, lambda: self.conn.execute(f"CREATE VIRTUAL TABLE {table} USING vec0({col})"))

    def _load_vec_extension(self, ext_path: str) -> None:
        if ext_path == "auto":
            ext_path = sqlite_vec.loadable_path()

        try:
            self.conn.enable_load_extension(True)
        except AttributeError as exc:
            raise RuntimeError(
                "This Python build's sqlite3 module does not support loading extensions "
                "(enable_load_extension is missing). This usually means a macOS Python "
                "linked against Apple's SQLite, which disables extension loading -- the "
                "system Python and the CPython installed by actions/setup-python both are. "
                "Install Python via Homebrew (`brew install python`), uv (`uv python install "
                "<version>`), or pyenv with "
                "`PYTHON_CONFIGURE_OPTS='--enable-loadable-sqlite-extensions' pyenv install "
                "<version>`, which link against a SQLite that allows it."
            ) from exc
        try:
            self.conn.load_extension(ext_path)
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"Failed to load the sqlite-vec extension from {ext_path!r}. Make sure the "
                "'sqlite-vec' package is installed for your platform (`pip install "
                "sqlite-vec`), or pass an explicit vec_ext_path=... to Index.open()."
            ) from exc
        finally:
            self.conn.enable_load_extension(False)

    def _flush_payloads(self, table: str, payload_batch: list, text_batch: "list | None") -> "dict[str, int]":
        """Upsert *payload_batch* (``(id, payload_json)`` pairs) into
        *table* — an ``id`` that already exists keeps its ``rowid``
        (SQLite UPDATE-in-place semantics), which is what lets a
        re-indexed document/query's ``vec0`` rows stay in sync instead of
        going stale under a new rowid. Returns the resulting ``{id:
        rowid}`` map for the whole batch, used to key the embedding
        inserts. *text_batch*, if given, is (re)written into
        ``documents_fts`` (documents only)."""
        self.conn.executemany(
            f"INSERT INTO {table} (id, payload) VALUES (?, ?) "
            "ON CONFLICT(id) DO UPDATE SET payload = excluded.payload",
            payload_batch,
        )
        if text_batch:
            # FTS5 has no INSERT OR REPLACE, so delete first.
            ids = [row[0] for row in text_batch]
            placeholders = ",".join("?" for _ in ids)
            self.conn.execute(f"DELETE FROM documents_fts WHERE id IN ({placeholders})", ids)
            self.conn.executemany("INSERT INTO documents_fts (id, text) VALUES (?, ?)", text_batch)
        return self._rowids_for_ids(table, [row[0] for row in payload_batch])

    def _flush_vec_embeddings(
        self, table: str, id_rowids: "dict[str, int]", emb_batch: list, precisions: "list[str]"
    ) -> None:
        """Write *emb_batch* (``(id, float32 ndarray)`` pairs) into the
        ``vec0`` table for each of *precisions*, creating it on first use.
        Existing rows for the same rowid are cleared first (``vec0`` has
        no ``INSERT OR REPLACE``), mirroring :meth:`_flush_payloads`'s FTS5
        handling."""
        rows = []
        for item_id, vector in emb_batch:
            if vector.ndim != 1:
                raise ValueError(f"Expected a one-dimensional embedding for {item_id!r}")
            rows.append((id_rowids[item_id], vector.tobytes()))
        rowids = list(id_rowids.values())
        placeholders = ",".join("?" for _ in rowids)
        for precision in _PRECISIONS:
            vec_table = f"vec_{table}_{precision}"
            insert_rows = bool(rows) and precision in precisions
            if insert_rows:
                self._ensure_vec_table(vec_table, precision, len(emb_batch[0][1]))
            elif not self._table_exists(vec_table):
                continue
            self.conn.execute(f"DELETE FROM {vec_table} WHERE rowid IN ({placeholders})", rowids)
            if insert_rows:
                expr = _QUANTIZE_EXPR[precision]
                self.conn.executemany(f"INSERT INTO {vec_table} (rowid, embedding) VALUES (?, {expr})", rows)
                self._preserve_undefined(vec_table, precision, placeholders, rowids)

    def close(self) -> None:
        self.conn.close()
        self._live_floats.clear()
