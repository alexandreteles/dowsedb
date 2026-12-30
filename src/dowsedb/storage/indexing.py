"""Batch document and query indexing, Tantivy synchronization, and metadata updates.

This module executes atomic per-batch SQLite writes that preserve existing
rowids, update vector tables and change logs, queue or stream Tantivy updates,
compact Tantivy segments, and patch non-indexed document metadata fields.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import nullcontext
from itertools import chain, islice
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm import tqdm

from ..search.precision import PRECISIONS
from . import vectors as vector_storage
from .sqlite import (
    bump_lexical_version,
    document_metadata_row,
    record_vector_changes,
    rowids_for_ids,
    savepoint,
    store_query_text_field,
    table_exists,
    total_changes,
)
from .tables import index_records

if TYPE_CHECKING:
    import sqlite3

_EOF = object()


def index_rows(
    conn: sqlite3.Connection,
    rows: Iterator[dict[str, Any]],
    *,
    table: str,
    id_field: str,
    text_field: str,
    embedding_field: str,
    batch_size: int,
    limit: int | None,
    store_full_embeddings: bool,
    store_int8_embeddings: bool,
    store_int16_embeddings: bool = True,
    store_int4_embeddings: bool = False,
    model: Any,
    lexical_store: Any = None,
    decode_payload: Callable[[Any], Any] | None = None,
    in_batch: bool = False,
    batch_lexical_queue: list[Any] | None = None,
    lang_field: str | None = "lang",
) -> None:
    """Ingest rows into SQLite `table`, Tantivy (for documents), and vector tables.

    Updates rows, `lexical_version`, `vector_version`, and `dowse_vector_log`
    in one transaction per batch. Duplicate IDs within one batch keep their
    last value.

    Args:
        conn (sqlite3.Connection): Writable SQLite or `libsql` connection.
        rows (Iterator[dict[str, Any]]): Stream of row dictionaries.
        table (str): Target table (`"documents"` or `"queries"`).
        id_field (str): External ID key in each row.
        text_field (str): Text key in each row.
        embedding_field (str): Optional precomputed vector key in each row.
        batch_size (int): Positive number of rows per write batch.
        limit (int | None): Optional maximum number of rows to consume.
        store_full_embeddings (bool): Persist `float32` vectors.
        store_int8_embeddings (bool): Persist `int8` vectors.
        store_int16_embeddings (bool): Persist `int16` vectors.
        store_int4_embeddings (bool): Persist packed `int4` vectors.
        model (Any): Optional embedding model for on-the-fly encoding.
        lexical_store (Any): `TantivyStore` for document indexing, or `None`.
        decode_payload (Callable[[Any], Any] | None): JSON decoder for rebuilds.
        in_batch (bool): `True` when called inside `Index.batch()`.
        batch_lexical_queue (list[Any] | None): Queue collecting Tantivy updates
            until `Index.batch()` commits.
        lang_field (str | None): Optional per-document language field name.

    Raises:
        ValueError: If `batch_size < 1`, an embedding is invalid, or the model
            returns a mismatched number of vectors.
        KeyError: If a row misses `id_field` (or `text_field` for documents).
        sqlite3.OperationalError: If vector dimensions do not match existing
            vector tables.
    """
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

    stored_lang_field = "" if not lang_field else str(lang_field)
    progress = tqdm(
        rows, desc=f"Indexing {table}", unit="rows", unit_scale=True, total=limit, delay=0.2
    )
    with progress:
        records = index_records(
            progress,
            id_field,
            text_field,
            embedding_field,
            table == "queries",
            lang_field=stored_lang_field or None,
        )
        # Repeated IDs take their last payload, text, and vector in each batch.
        first_batch = dict(islice(records, batch_size))
        if not first_batch:
            return
        peeked = next(records, _EOF)
        if peeked is _EOF:
            lexical_update = _write_batch(
                conn, table, first_batch, precisions, text_field, stored_lang_field, model
            )
            if lexical_update is not None and lexical_store is not None:
                if in_batch and batch_lexical_queue is not None:
                    batch_lexical_queue.append(lexical_update)
                elif not conn.in_transaction:
                    lexical_store.stage_batch(conn, decode_payload, *lexical_update)
            return

        records = chain((peeked,), records)
        in_tx = in_batch or conn.in_transaction
        use_bulk = table == "documents" and lexical_store is not None and not in_tx
        stream_ctx = lexical_store.bulk_session(conn, decode_payload) if use_bulk else nullcontext()
        call_tx = savepoint(conn) if in_tx else nullcontext()
        queue_mark = (
            len(batch_lexical_queue) if in_batch and batch_lexical_queue is not None else None
        )
        try:
            with call_tx, stream_ctx as feed_lexical:
                batch = first_batch
                while batch:
                    lexical_update = _write_batch(
                        conn, table, batch, precisions, text_field, stored_lang_field, model
                    )
                    if lexical_update is not None and lexical_store is not None:
                        if in_batch and batch_lexical_queue is not None:
                            batch_lexical_queue.append(lexical_update)
                        elif feed_lexical is not None:
                            feed_lexical(*lexical_update)
                    batch = dict(islice(records, batch_size))
        except BaseException:
            if queue_mark is not None and batch_lexical_queue is not None:
                del batch_lexical_queue[queue_mark:]
            raise


def _write_batch(
    conn: sqlite3.Connection,
    table: str,
    batch: dict,
    precisions: list[str],
    text_field: str,
    lang_field: str,
    model,
):
    payloads, texts, embeddings, pending = [], [], [], []
    for item_id, (payload, text, vector, doc_lang) in batch.items():
        if table == "documents":
            payloads.append((item_id, payload, text_field, lang_field))
            texts.append((item_id, text, doc_lang))
        else:
            payloads.append((item_id, payload))
        if vector is not None:
            embeddings.append((item_id, np.asarray(vector, dtype=np.float32)))
        elif model is not None and text is not None:
            pending.append((item_id, text))
    if pending:
        _encode_pending_texts(model, pending, embeddings, table == "queries")
    with savepoint(conn, immediate=True):
        id_rowids, existing = _flush_payloads(conn, table, payloads)
        if table == "queries":
            store_query_text_field(conn, text_field, batch)
        _flush_vector_embeddings(
            conn, table, id_rowids, list(existing.values()), embeddings, precisions
        )
        new_version = bump_lexical_version(conn) if table == "documents" else None
    if table == "documents":
        assert new_version is not None
        return list(existing), texts, new_version - 1, new_version
    return None


def _encode_pending_texts(model, pending, embedding_batch, is_query: bool) -> None:
    texts = [text for _, text in pending]
    encoded_vectors = model.encode_queries(texts) if is_query else model.encode_documents(texts)
    if len(encoded_vectors) != len(pending):
        raise ValueError("Encoder returned a different number of vectors than input texts")
    for (item_id, _), vector in zip(pending, encoded_vectors, strict=True):
        embedding_batch.append((item_id, np.asarray(vector, dtype=np.float32)))


def _flush_payloads(
    conn: sqlite3.Connection,
    table: str,
    payload_batch: list,
) -> tuple[dict[str, int], dict[str, int]]:
    """Upsert *payload_batch* into *table*, preserving existing rowids."""
    item_ids = [row[0] for row in payload_batch]
    existing = rowids_for_ids(conn, table, item_ids)
    if table == "documents":
        conn.executemany(
            "INSERT INTO documents (id, payload, text_field, lang_field) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET payload = excluded.payload, "
            "text_field = excluded.text_field, lang_field = excluded.lang_field",
            payload_batch,
        )
    else:
        conn.executemany(
            f"INSERT INTO {table} (id, payload) VALUES (?, ?) "
            "ON CONFLICT(id) DO UPDATE SET payload = excluded.payload",
            payload_batch,
        )
    id_rowids = rowids_for_ids(conn, table, item_ids)
    return id_rowids, existing


def _flush_vector_embeddings(
    conn: sqlite3.Connection,
    table: str,
    id_rowids: dict[str, int],
    existing_rowids: list[int],
    embedding_batch: list,
    precisions: list[str],
) -> None:
    """Replace all stored precisions for the affected payload row IDs."""
    deleted_any = False
    if existing_rowids:
        delete_rows = [(rowid,) for rowid in existing_rowids]
        for precision in PRECISIONS:
            target_table = f"vec_{table}_{precision}"
            if table_exists(conn, target_table):
                conn.executemany(f"DELETE FROM {target_table} WHERE rowid = ?", delete_rows)
                deleted_any = True
    ordered_rowids: list[int] = []
    if embedding_batch:
        dim, matrix = vector_storage.batch_matrix(embedding_batch)
        ordered_rowids = [id_rowids[item_id] for item_id, _ in embedding_batch]
        for precision in precisions:
            target_table = f"vec_{table}_{precision}"
            vector_storage.ensure_vector_table(conn, target_table, precision, dim)
            blobs = vector_storage.encode_batch(matrix, precision)
            conn.executemany(
                f"INSERT INTO {target_table}(rowid,embedding) VALUES (?,?)",
                list(zip(ordered_rowids, blobs, strict=True)),
            )
    if table == "documents":
        affected = list(ordered_rowids)
        if deleted_any:
            affected.extend(existing_rowids)
        if affected:
            record_vector_changes(conn, affected)


def optimize_fts(
    conn: sqlite3.Connection, lexical_store: Any, decode_payload: Callable[[Any], Any]
) -> None:
    """Merge Tantivy index segments without invalidating cached vector matrices.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        lexical_store (Any): `TantivyStore` managing the full-text index.
        decode_payload (Callable[[Any], Any]): JSON payload decoder.
    """
    lexical_store.optimize(conn, decode_payload)


def update_metadata(
    conn: sqlite3.Connection,
    documents: Mapping[str, Any],
    vector_store: Any,
    updates: Mapping[str, Mapping[str, Any]],
    *,
    id_field: str = "id",
    text_field: str = "text",
    embedding_field: str = "emb",
    protect_lang: bool = False,
) -> None:
    """Patch non-indexed document fields in one transaction.

    Updates top-level keys in `documents.payload` without modifying Tantivy or
    vector tables, and adjusts `vector_store.ignored_changes` so cached vector
    sidecars stay warm.

    Args:
        conn (sqlite3.Connection): Writable SQLite or `libsql` connection.
        documents (Mapping[str, Any]): `PayloadTable` view for `documents`.
        vector_store (Any): `VectorStore` tracking ignored SQLite change counts.
        updates (Mapping[str, Mapping[str, Any]]): Mapping from document ID to
            top-level metadata field updates.
        id_field (str): ID field name used during indexing.
        text_field (str): Text field name used during indexing.
        embedding_field (str): Embedding field name used during indexing.
        protect_lang (bool): Reject patches touching each document's stored
            `lang_field` when per-document stemming is enabled.

    Raises:
        KeyError: If any document ID in `updates` is missing.
        ValueError: If a patch is not a mapping, modifies a protected indexed
            field, or uses mismatched `id_field` or `text_field`.
    """
    protected_fields = {id_field, text_field, embedding_field}
    decode_payload = getattr(documents, "_decode", json.loads)
    changes_before = total_changes(conn)
    with savepoint(conn, immediate=True):
        for doc_id, patch in updates.items():
            if not isinstance(patch, Mapping) or protected_fields.intersection(patch):
                raise ValueError("A metadata patch must be a mapping of non-indexed fields")
            doc_id = str(doc_id)
            payload, stored_text_field, stored_lang_field = document_metadata_row(
                conn, doc_id, decode_payload
            )
            row_protected = {stored_text_field}
            if protect_lang and stored_lang_field:
                row_protected.add(stored_lang_field)
            if row_protected.intersection(patch):
                raise ValueError("A metadata patch must be a mapping of non-indexed fields")
            if (
                stored_text_field != text_field
                or id_field not in payload
                or str(payload[id_field]) != doc_id
                or text_field not in payload
            ):
                raise ValueError("Supply the ID and text fields used to index this document")
            payload.update(patch)
            conn.execute(
                "UPDATE documents SET payload=? WHERE id=?",
                (json.dumps(payload, ensure_ascii=False), doc_id),
            )
    if not conn.in_transaction:
        vector_store.ignored_changes += total_changes(conn) - changes_before
