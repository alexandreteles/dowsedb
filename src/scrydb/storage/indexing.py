"""Batch document/query indexing, FTS5 synchronization, and metadata updates."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from itertools import islice
from typing import Iterator

import numpy as np
from tqdm import tqdm

from ..search.precision import PRECISIONS
from . import vectors as vector_storage
from .sqlite import rowids_for_ids, savepoint, store_query_text_field, table_exists, total_changes
from .tables import index_records


def index_rows(
    conn: sqlite3.Connection,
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
    store_int16_embeddings: bool = True,
    store_int4_embeddings: bool = False,
    model,
) -> None:
    """Ingest normalized rows into *table*, FTS5, and vector tables in atomic batches."""
    precisions = ["binary"]
    if store_int4_embeddings:
        precisions.append("int4")
    if store_int8_embeddings:
        precisions.append("int8")
    if store_int16_embeddings:
        precisions.append("int16")
    if store_full_embeddings:
        precisions.append("float")

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if limit is not None:
        rows = islice(rows, max(0, limit))

    progress = tqdm(rows, desc=f"Indexing {table}", unit="rows", unit_scale=True, total=limit)
    with progress:
        records = index_records(progress, id_field, text_field, embedding_field, table == "queries")
        # Repeated IDs take their last payload, text, and vector in this batch.
        while batch := dict(islice(records, batch_size)):
            _write_batch(conn, table, batch, precisions, text_field, model)


def _write_batch(conn: sqlite3.Connection, table: str, batch: dict, precisions: "list[str]", text_field: str, model):
    payloads, texts, embeddings, pending = [], [], [], []
    for item_id, (payload, text, vector) in batch.items():
        payloads.append((item_id, payload))
        if table == "documents":
            texts.append((item_id, text))
        if vector is not None:
            embeddings.append((item_id, np.asarray(vector, dtype=np.float32)))
        elif model is not None and text is not None:
            pending.append((item_id, text))
    if pending:
        _encode_pending_texts(model, pending, embeddings, table == "queries")
    with conn:
        id_rowids, existing_rowids = _flush_payloads(conn, table, payloads, texts)
        if table == "queries":
            store_query_text_field(conn, text_field, batch)
        _flush_vector_embeddings(conn, table, id_rowids, existing_rowids, embeddings, precisions)


def _encode_pending_texts(model, pending, embedding_batch, is_query: bool) -> None:
    texts = [text for _, text in pending]
    encoded_vectors = model.encode_queries(texts) if is_query else model.encode_documents(texts)
    if len(encoded_vectors) != len(pending):
        raise ValueError("Encoder returned a different number of vectors than input texts")
    for (item_id, _), vector in zip(pending, encoded_vectors):
        embedding_batch.append((item_id, np.asarray(vector, dtype=np.float32)))


def _flush_payloads(
    conn: sqlite3.Connection,
    table: str,
    payload_batch: list,
    text_batch: "list | None",
) -> "tuple[dict[str, int], list[int]]":
    """Upsert *payload_batch* into *table*, preserving existing rowids and
    synchronizing ``documents_fts`` by rowid."""
    item_ids = [row[0] for row in payload_batch]
    existing = rowids_for_ids(conn, table, item_ids)
    conn.executemany(
        f"INSERT INTO {table} (id, payload) VALUES (?, ?) "
        "ON CONFLICT(id) DO UPDATE SET payload = excluded.payload",
        payload_batch,
    )
    id_rowids = rowids_for_ids(conn, table, item_ids)
    if text_batch:
        if existing:
            conn.executemany(
                "DELETE FROM documents_fts WHERE rowid = ?",
                [(rowid,) for rowid in existing.values()],
            )
        conn.executemany(
            "INSERT INTO documents_fts (rowid, id, text) VALUES (?, ?, ?)",
            [(id_rowids[doc_id], doc_id, text) for doc_id, text in text_batch],
        )
    return id_rowids, list(existing.values())


def _flush_vector_embeddings(
    conn: sqlite3.Connection,
    table: str,
    id_rowids: "dict[str, int]",
    existing_rowids: "list[int]",
    embedding_batch: list,
    precisions: "list[str]",
) -> None:
    """Replace all stored precisions for the affected payload row IDs."""
    if existing_rowids:
        delete_rows = [(rowid,) for rowid in existing_rowids]
        for precision in PRECISIONS:
            target_table = f"vec_{table}_{precision}"
            if table_exists(conn, target_table):
                conn.executemany(f"DELETE FROM {target_table} WHERE rowid = ?", delete_rows)
    if not embedding_batch:
        return
    dim = vector_storage.batch_dimension(embedding_batch)
    for precision in precisions:
        target_table = f"vec_{table}_{precision}"
        vector_storage.ensure_vector_table(conn, target_table, precision, dim)
        rows = [(id_rowids[item_id], vector_storage.encode(vector, precision)) for item_id, vector in embedding_batch]
        conn.executemany(f"INSERT INTO {target_table}(rowid,embedding) VALUES (?,?)", rows)


def optimize_fts(conn: sqlite3.Connection, live_cache: vector_storage.LiveCache) -> None:
    """Merge FTS5 index segments without invalidating cached vector matrices."""
    changes_before = total_changes(conn)
    with savepoint(conn):
        conn.execute("INSERT INTO documents_fts(documents_fts) VALUES ('optimize')")
    live_cache.ignored_changes += total_changes(conn) - changes_before


def update_metadata(
    conn: sqlite3.Connection,
    documents: Mapping,
    live_cache: vector_storage.LiveCache,
    updates: Mapping,
    *,
    id_field: str = "id",
    text_field: str = "text",
    embedding_field: str = "emb",
) -> None:
    """Patch top-level document fields in one transaction, preserving indexed text and vectors."""
    protected_fields = {id_field, text_field, embedding_field}
    changes_before = total_changes(conn)
    with savepoint(conn):
        for doc_id, patch in updates.items():
            if not isinstance(patch, Mapping) or protected_fields.intersection(patch):
                raise ValueError("A metadata patch must be a mapping of non-indexed fields")
            doc_id = str(doc_id)
            payload = documents[doc_id]
            if id_field not in payload or str(payload[id_field]) != doc_id or text_field not in payload:
                raise ValueError("Supply the ID and text fields used to index this document")
            payload.update(patch)
            conn.execute(
                "UPDATE documents SET payload=? WHERE id=?",
                (json.dumps(payload, ensure_ascii=False), doc_id),
            )
    live_cache.ignored_changes += total_changes(conn) - changes_before
