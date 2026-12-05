"""SQLite schema setup, transaction helpers, JSON decoding, and rowid lookups."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from functools import wraps

from . import migration, vectors


def chunks(values, size: int = 900):
    """Yield slices of *values* sized safely below SQLite's bound-parameter limit."""
    for start in range(0, len(values), size):
        yield values[start:start + size]


@contextmanager
def savepoint(conn: sqlite3.Connection):
    """Wrap writes or snapshot reads in a named SQLite savepoint."""
    conn.execute("SAVEPOINT scry_edit")
    try:
        yield
    except BaseException:
        if conn.in_transaction:
            try:
                conn.execute("ROLLBACK TO scry_edit")
                conn.execute("RELEASE scry_edit")
            except sqlite3.OperationalError:
                pass
        raise
    else:
        conn.execute("RELEASE scry_edit")


def read_transaction(method):
    """Run an Index method inside a consistent committed-read savepoint when not already in a transaction."""
    @wraps(method)
    def read(self, *args, **kwargs):
        if self.conn.in_transaction:
            return method(self, *args, **kwargs)
        with savepoint(self.conn):
            self._committed_read = True
            try:
                return method(self, *args, **kwargs)
            finally:
                self._committed_read = False
    return read


def json_decoder():
    """Return a fast msgspec JSON decoder when available, falling back to stdlib json.loads."""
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


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def is_snapshot(conn: sqlite3.Connection) -> bool:
    application_id, = conn.execute("PRAGMA application_id").fetchone()
    return application_id == migration.SNAPSHOT_ID


def create_tables(conn: sqlite3.Connection) -> None:
    """Initialize core documents, FTS5, queries, and vector metadata tables."""
    if is_snapshot(conn):
        raise ValueError("Open this read-only generation with Snapshot.open(directory)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS documents "
        "(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL)"
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
        USING fts5(id UNINDEXED, text, tokenize='porter')
        """
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS queries "
        "(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL)"
    )
    vectors.metadata(conn)
    migration.mark(conn)
    conn.commit()


def rowids_for_ids(conn: sqlite3.Connection, collection: str, ids: "list[str]") -> "dict[str, int]":
    string_ids = [str(item_id) for item_id in ids]
    rowids: dict[str, int] = {}
    for group in chunks(string_ids):
        placeholders = ",".join("?" for _ in group)
        cursor = conn.execute(f"SELECT id, rowid FROM {collection} WHERE id IN ({placeholders})", group)
        rowids.update(cursor.fetchall())
    return rowids


def documents_for_rowids(conn: sqlite3.Connection, rowids, include_documents: bool):
    unique_rowids = list(dict.fromkeys(rowids))
    result = {}
    if not unique_rowids:
        return result
    select = "SELECT rowid, id, payload FROM documents" if include_documents else "SELECT rowid, id FROM documents"
    for group in chunks(unique_rowids):
        placeholders = ",".join("?" for _ in group)
        rows = conn.execute(f"{select} WHERE rowid IN ({placeholders})", group)
        if include_documents:
            for rowid, doc_id, payload in rows:
                result[rowid] = (doc_id, payload)
        else:
            result.update(rows)
    return result


def has_query_text_field(conn: sqlite3.Connection) -> bool:
    return any(row[1] == "text_field" for row in conn.execute("PRAGMA table_info(queries)"))


def store_query_text_field(conn: sqlite3.Connection, field: str, ids) -> None:
    if not has_query_text_field(conn):
        if field == "text":
            return
        conn.execute("ALTER TABLE queries ADD COLUMN text_field TEXT NOT NULL DEFAULT 'text'")
    conn.executemany("UPDATE queries SET text_field=? WHERE id=?", ((field, query_id) for query_id in ids))


def stored_query_texts(
    conn: sqlite3.Connection,
    query_ids: "list[str]",
    has_field_column: bool,
    decode_payload,
) -> "dict[str, str | None]":
    # Old database files have only id and payload. Reading them never needs
    # a schema write. Custom field names can differ between query rows.
    column = "text_field" if has_field_column else "'text'"
    texts: dict[str, "str | None"] = {}
    for group in chunks(query_ids):
        placeholders = ",".join("?" for _ in group)
        rows = conn.execute(
            f"SELECT id, payload, {column} FROM queries WHERE id IN ({placeholders})", group
        )
        for query_id, payload, field in rows:
            value = decode_payload(payload).get(field)
            texts[query_id] = None if value is None else str(value)
    return texts
