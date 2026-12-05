"""Stored/encoded query-vector resolution and streaming SQLite fallback scoring."""
from __future__ import annotations

import heapq
import sqlite3
from itertools import repeat
from math import isfinite

import numpy as np

from ..storage import vectors as vector_storage
from ..storage.sqlite import chunks, has_query_text_field, stored_query_texts, table_exists
from ..vector.matrix import workspace
from .precision import NUMPY_DTYPE, POPCOUNT_U8, PRECISIONS, valid_distance


def resolve_query_ids(queries: "str | list[str] | None", stored_queries) -> "list[str]":
    if queries is None:
        return list(stored_queries)
    if isinstance(queries, str):
        return [queries]
    return [str(query_id) for query_id in queries]


def require_vector_dim(conn: sqlite3.Connection, precision: str) -> "int | None":
    dim = vector_storage.vector_dimension(conn, f"vec_documents_{precision}")
    if dim is not None:
        return dim
    if conn.execute("SELECT 1 FROM documents LIMIT 1").fetchone() is None:
        return None
    raise RuntimeError(f"The documents collection has no {precision} vector index")


def resolve_query_blob(precision: str, vectors: dict, dim: int) -> bytes:
    source = precision if precision in vectors else "float"
    value = vectors[source]
    if source != precision:
        vector = np.frombuffer(value, np.float32)
        if vector.size != dim:
            raise sqlite3.OperationalError(f"Dimension mismatch: expected {dim} components")
        return vector_storage.encode(vector, precision)
    if len(value) != vector_storage.byte_size(precision, dim):
        raise sqlite3.OperationalError(f"Dimension mismatch: expected {dim} components")
    return value


def _fetch_query_blobs(conn: sqlite3.Connection, query_ids, precision: str, stored: dict) -> None:
    for group in chunks(query_ids):
        placeholders = ",".join("?" for _ in group)
        rows = conn.execute(
            f"SELECT d.id, v.embedding FROM vec_queries_{precision} v "
            f"JOIN queries d ON d.rowid = v.rowid WHERE d.id IN ({placeholders})",
            group,
        )
        for query_id, blob in rows:
            stored[query_id][precision] = blob


def _stored_query_vectors_batch(conn: sqlite3.Connection, query_ids, precisions, available):
    unique_ids = list(dict.fromkeys(query_ids))
    stored = {query_id: {} for query_id in unique_ids}
    if not unique_ids or not available:
        return stored
    for precision in precisions & available:
        _fetch_query_blobs(conn, unique_ids, precision, stored)
    if "float" not in precisions and "float" in available:
        need_float = [query_id for query_id, vecs in stored.items() if not (precisions <= vecs.keys())]
        _fetch_query_blobs(conn, need_float, "float", stored)
    return stored


def _encode_missing_vectors(model, queries, vectors, precisions):
    missing = {}
    for position, (query_id, text) in enumerate(queries):
        stored = vectors[position]
        if "float" in stored or precisions <= stored.keys():
            continue
        if text is None:
            raise ValueError(f"Query {query_id!r} has no compatible embedding or text to encode")
        if model is None:
            raise RuntimeError("No compatible query embedding. Attach a model or index a query vector.")
        missing[position] = text
    if not missing:
        return vectors
    encoded = model.encode_queries(list(missing.values()))
    if len(encoded) != len(missing):
        raise ValueError("Encoder returned a different number of vectors than input queries")
    for position, vector in zip(missing, encoded):
        vectors[position]["float"] = np.asarray(vector, dtype=np.float32).tobytes()
    return vectors


def resolve_query_vectors(conn: sqlite3.Connection, model, queries, precisions):
    """Use indexed vectors first; encode the remaining texts in one model call."""
    query_ids = [query_id for query_id, _ in queries if query_id is not None]
    available = {precision for precision in PRECISIONS if table_exists(conn, f"vec_queries_{precision}")} if query_ids else set()
    stored_map = _stored_query_vectors_batch(conn, query_ids, precisions, available)
    vectors = [dict(stored_map[query_id]) if query_id is not None else {} for query_id, _ in queries]
    return _encode_missing_vectors(model, queries, vectors, precisions)


def _ids_needing_text(group, stored_map, precisions, need_text: bool):
    if need_text:
        return group
    if not precisions:
        return []
    return [
        query_id
        for query_id in group
        if "float" not in stored_map[query_id] and not (precisions <= stored_map[query_id].keys())
    ]


def _batch_vectors_for_group(model, batch, stored_map, precisions):
    if not precisions:
        return repeat(None)
    return _encode_missing_vectors(model, batch, [dict(stored_map[query_id]) for query_id, _ in batch], precisions)


def iter_batch_query_inputs(conn: sqlite3.Connection, model, decode_payload, ids, precisions, *, need_text: bool = True):
    has_field_column = has_query_text_field(conn) if need_text else None
    available = {precision for precision in PRECISIONS if table_exists(conn, f"vec_queries_{precision}")} if precisions else set()
    for group in chunks(ids, 32):
        stored_map = _stored_query_vectors_batch(conn, group, precisions, available) if precisions else None
        text_ids = _ids_needing_text(group, stored_map, precisions, need_text)
        if text_ids and has_field_column is None:
            has_field_column = has_query_text_field(conn)
        texts = stored_query_texts(conn, text_ids, has_field_column, decode_payload) if text_ids else {}
        batch = [(query_id, texts.get(query_id)) for query_id in group]
        vectors = _batch_vectors_for_group(model, batch, stored_map, precisions)
        for (query_id, text), query_vectors in zip(batch, vectors):
            yield query_id, text, query_vectors


def stream_candidate_scores(conn: sqlite3.Connection, table: str, precision: str, blob: bytes, ids, limit: int, key: str = "d.id"):
    """Streaming fallback scorer used inside uncommitted caller transactions."""
    query_vector = np.frombuffer(blob, NUMPY_DTYPE[precision])
    select = f"SELECT d.id, v.embedding FROM documents d CROSS JOIN {table} v ON v.rowid=d.rowid"
    fetch_width = max(1, workspace(conn) // (2 * len(blob)))
    if ids is None:
        rows = _stream_cursor_scores(conn.execute(select), precision, query_vector, fetch_width)
    else:
        def selected():
            for group in chunks(ids):
                placeholders = ",".join("?" for _ in group)
                cursor = conn.execute(f"{select} WHERE {key} IN ({placeholders})", group)
                yield from _stream_cursor_scores(cursor, precision, query_vector, fetch_width)
        rows = selected()
    valid_hits = ((doc_id, score) for doc_id, score in rows if valid_distance(precision, score))
    if precision == "binary":
        return heapq.nsmallest(limit, valid_hits, key=lambda hit: (hit[1], hit[0]))
    return heapq.nsmallest(limit, valid_hits, key=lambda hit: (-hit[1], hit[0]))


def _stream_cursor_scores(cursor, precision: str, query_vector: np.ndarray, fetch_width: int):
    from ..vector.kernels import cosine_similarities, row_norms

    query_f64 = None if precision == "binary" else query_vector.astype(np.float64)
    query_norm = 0.0 if query_f64 is None else float(np.sqrt(np.dot(query_f64, query_f64)))
    if precision != "binary" and (query_norm == 0.0 or not isfinite(query_norm)):
        return
    while batch := cursor.fetchmany(fetch_width):
        doc_ids, blobs = zip(*batch)
        matrix = np.frombuffer(b"".join(blobs), query_vector.dtype).reshape(len(batch), -1)
        if precision == "binary":
            scores = POPCOUNT_U8[matrix ^ query_vector].sum(axis=1)
        else:
            scores = cosine_similarities(matrix, row_norms(matrix), query_f64, query_norm)
        yield from zip(doc_ids, scores.tolist())
