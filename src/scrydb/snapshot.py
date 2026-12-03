"""Publish a self-contained, read-only generation of a ScryDB index."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import _storage
from ._matrix import FloatMatrix, workspace
from .core import Index, SearchResult, _CAST_EXPR, _PRECISIONS, _SNAPSHOT_ID


def _copy_vectors(index, precision):
    source = f"vec_documents_{precision}"
    if index._table_exists(source):
        table = f"scry_snapshot_{precision}"
        index.conn.execute(f"CREATE TABLE {table}(id TEXT PRIMARY KEY, embedding BLOB NOT NULL)")
        index.conn.execute(
            f"INSERT INTO {table} SELECT d.id, v.embedding FROM {source} AS v "
            "CROSS JOIN documents AS d WHERE d.rowid=v.rowid"
        )


def _publish_vectors(index, stage, ann):
    if not index._native:
        for precision in _PRECISIONS:
            _copy_vectors(index, precision)
        return
    if ann:
        _copy_vectors(index, "float")
    dim = index._dimension("vec_documents_float")
    if dim is not None:
        FloatMatrix.read(index.conn, dim, stage)
    _copy_vectors(index, "binary")
    if index._table_exists("scry_snapshot_binary"):
        size = index.conn.execute("SELECT length(embedding) FROM scry_snapshot_binary LIMIT 1").fetchone()
        if size:
            dim = size[0] * 8
            _storage.init(index.conn, "scry_snapshot_binary", "binary", dim)
            index.conn.execute("SELECT vector_quantize('scry_snapshot_binary','embedding','qtype=1BIT')")
            index.conn.execute("INSERT INTO scry_vectors VALUES('scry_snapshot_binary',?)", (dim,))


def _graph_class():
    try:
        from usearch.index import Index as Graph
    except ImportError as exc:
        raise ImportError("Install scrydb[ann] to build or query an approximate search graph") from exc
    return Graph


def _unit_vectors(vectors):
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        squared_norms = np.einsum("ij,ij->i", vectors, vectors)
    if not np.all(np.isfinite(squared_norms) & (squared_norms > 0)):
        raise ValueError("Cosine search requires a finite, nonzero float32 norm for each vector")
    return vectors / np.sqrt(squared_norms)[:, None]


def _write_graph(index, path):
    graph_type = _graph_class()
    if not index._table_exists("scry_snapshot_float"):
        raise ValueError("Approximate search needs stored float document embeddings")
    rows = index.conn.execute("SELECT rowid, embedding FROM scry_snapshot_float ORDER BY rowid")
    graph = None
    while batch := rows.fetchmany(512):
        keys, blobs = zip(*batch)
        vectors = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(keys), -1)
        if graph is None:
            graph = graph_type(ndim=vectors.shape[1], metric="cos", dtype="f16", connectivity=16,
                               expansion_add=128, enable_key_lookups=False)
        graph.add(np.asarray(keys, dtype=np.uint64), _unit_vectors(vectors), threads=1)
    if graph is None:
        raise ValueError("Approximate search needs at least one float document embedding")
    graph.save(str(path))


class Snapshot(Index):
    """Read-only index generation. Each reader maps the same published files."""

    @classmethod
    def build(cls, index: Index, directory, *, ann=False) -> None:
        """Publish to a new directory. An optional HNSW graph enables nearest()."""
        target = Path(directory).absolute()
        if target.exists():
            raise FileExistsError(target)
        if index.conn.in_transaction:
            raise ValueError("Finish the current transaction before publishing a snapshot")
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "generation"
            stage.mkdir()
            db = stage / "index.sqlite"
            # Build every derived table from the backup, even if the live writer moves on.
            with index._backup(db, index._vec_ext_path) as frozen:
                if index._vec_ext_path == "auto" and not frozen._native:
                    frozen._upgrade_vectors()
                with frozen.conn:
                    _publish_vectors(frozen, stage, ann)
                    frozen.conn.execute(f"PRAGMA application_id={_SNAPSHOT_ID}")
                    graph_id = os.urandom(16) if ann else None
                    frozen.conn.execute("CREATE TABLE scry_snapshot_v1(graph_id BLOB)")
                    frozen.conn.execute("INSERT INTO scry_snapshot_v1 VALUES (?)", (graph_id,))
                if ann:
                    _write_graph(frozen, stage / f"{graph_id.hex()}.usearch")
            stage.rename(target)

    def __init__(self, db_path, vec_ext_path="auto"):
        self.db_path = Path(db_path).resolve()
        self._graph = None
        db = self.db_path / "index.sqlite"
        self.conn = sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            self._configure(vec_ext_path)
            if not self._is_snapshot():
                raise ValueError("Open a generation published by Snapshot.build()")
            self._graph_id = self.conn.execute("SELECT graph_id FROM scry_snapshot_v1").fetchone()[0]
            self.conn.execute(f"PRAGMA mmap_size={db.stat().st_size}")
            self._packed = super()._dimension("scry_snapshot_binary")
            if self._packed:
                _storage.init(self.conn, "scry_snapshot_binary", "binary", self._packed)
                self.conn.execute("SELECT vector_quantize_preload('scry_snapshot_binary','embedding')")
            if self._dimension("vec_documents_float") is not None:
                self._mapped = FloatMatrix.open(self.db_path)
        except BaseException:
            self.conn.close()
            raise

    def _float_keys(self, queries, dim, k):
        return self._mapped.nearest(queries, k, workspace(self.conn)).tolist()

    def _dimension(self, table):
        if table == "vec_documents_binary":
            return self._packed
        return super()._dimension(table)

    def _vector_scan(self, table, precision, dim, value, expr, limit):
        if precision == "binary":
            return self.conn.execute(
                f"SELECT d.id,v.distance FROM vector_quantize_scan('scry_snapshot_binary','embedding',{expr},?) v "
                "CROSS JOIN scry_snapshot_binary d ON d.rowid=v.rowid ORDER BY v.distance", (value, limit))
        return super()._vector_scan(table, precision, dim, value, expr, limit)

    def _candidate_source(self, table, precision):
        if self._native and precision != "binary":
            return super()._candidate_source(table, precision)
        return f"scry_snapshot_{precision} AS d", _CAST_EXPR[precision].replace("?", "d.embedding")

    def _open_graph(self):
        if self._graph is not None:
            return self._graph
        if self._graph_id is None:
            raise ValueError("Publish this snapshot with ann=True to use nearest()")
        path = self.db_path / f"{self._graph_id.hex()}.usearch"
        if not path.is_file():
            raise FileNotFoundError(path)
        self._graph = _graph_class().restore(str(path), view=True, enable_key_lookups=False)
        return self._graph

    def nearest(self, query_embedding, *, top_k=10, search_depth=128):
        """Search the cosine HNSW graph. Higher search_depth trades latency for recall.

        Recompute the returned neighbors' scores with the original float32 vectors.
        """
        return self.nearest_batch([query_embedding], top_k=top_k, search_depth=search_depth)[0]

    def nearest_batch(self, query_embeddings, *, top_k=10, search_depth=128):
        """Search one batch of vectors and return a list of ranked hits per input row."""
        if not 1 <= top_k <= search_depth:
            raise ValueError("Approximate search requires search_depth >= top_k >= 1")
        vectors = np.asarray(query_embeddings, dtype=np.float32, order="C")
        if vectors.ndim and len(vectors) == 0:
            return []
        graph = self._open_graph()
        if vectors.ndim != 2 or vectors.shape[1] != graph.ndim:
            raise ValueError(f"Expected rows of {graph.ndim} dimensions")
        unit_vectors = _unit_vectors(vectors)
        graph.expansion_search = search_depth
        limit = min(top_k, len(graph))
        matches = graph.search(unit_vectors, limit, threads=1)
        rows = (matches,) if len(vectors) == 1 else matches
        return [self._neighbor_hits(v, row.keys, limit) for v, row in zip(vectors, rows)]

    def _neighbor_hits(self, vector, keys, limit):
        if len(keys) < limit:
            # Repeated vectors can leave fewer than k reachable neighbors in HNSW.
            unit_vector = _unit_vectors(vector[None, :])[0]
            keys = self._graph.search(unit_vector, limit, threads=1, exact=True).keys
        hits = []
        blob = vector.tobytes()
        for start in range(0, len(keys), 900):
            group = keys[start:start + 900].tolist()
            marks = ",".join("?" for _ in group)
            rows = self.conn.execute(
                "SELECT v.id, d.payload, vec_distance_cosine(v.embedding, vec_f32(?)) "
                "FROM scry_snapshot_float AS v CROSS JOIN documents AS d "
                f"WHERE v.rowid IN ({marks}) AND d.id=v.id", (blob, *group))
            hits.extend(SearchResult(id=i, document=self._decode_payload(payload), cosine_similarity=1.0-distance)
                        for i, payload, distance in rows)
        return sorted(hits, key=lambda hit: (-hit.cosine_similarity, hit.id))

    def close(self):
        self._graph = self._mapped = None
        super().close()
