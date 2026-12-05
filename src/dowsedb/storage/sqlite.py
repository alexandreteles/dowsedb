"""SQLite schema setup, transaction helpers, JSON decoding, and rowid lookups."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from functools import wraps
from pathlib import Path

from . import vectors

SNAPSHOT_ID = 0x44575345  # DWSE
BACKENDS = ("sqlite", "libsql")


def connect(
    db_path: "str | Path",
    *,
    backend: str = "sqlite",
    readonly: bool = False,
    **connect_kwargs,
):
    """Open a SQLite or opt-in libSQL database connection."""
    if backend == "sqlite":
        if readonly:
            uri = Path(db_path).as_uri() + "?mode=ro&immutable=1"
            return sqlite3.connect(uri, uri=True, **connect_kwargs)
        return sqlite3.connect(db_path, **connect_kwargs)
    if backend == "libsql":
        try:
            import libsql
        except ImportError as exc:
            raise ImportError(
                "The 'libsql' backend requires the optional libsql package. "
                "Install it with: pip install 'dowsedb[libsql]'"
            ) from exc
        target = Path(db_path).as_uri() + "?mode=ro&immutable=1" if readonly else str(db_path)
        return libsql.connect(target, **connect_kwargs)
    raise ValueError(f"Unknown backend {backend!r}; expected one of {BACKENDS}")


def configure_wal(conn) -> None:
    """Enable WAL journaling and ``synchronous=NORMAL`` for faster concurrent writes."""
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")


def total_changes(conn) -> int:
    """Return cumulative row modifications for *conn* across sqlite3 and libsql."""
    changes = getattr(conn, "total_changes", None)
    if changes is not None:
        return changes
    return conn.execute("SELECT total_changes()").fetchone()[0]


def connection_stamp(conn) -> tuple[int, int]:
    """Return ``(data_version, total_changes)`` in a single query."""
    changes = getattr(conn, "total_changes", None)
    if changes is not None:
        data_version, = conn.execute("PRAGMA data_version").fetchone()
        return data_version, changes
    return conn.execute(
        "SELECT (SELECT data_version FROM pragma_data_version), total_changes()"
    ).fetchone()


def backup_database(conn, destination: Path) -> None:
    """Write a consistent copy of *conn* to *destination*."""
    backup_fn = getattr(conn, "backup", None)
    if backup_fn is not None:
        with closing(sqlite3.connect(destination)) as copy:
            backup_fn(copy)
    else:
        conn.execute("VACUUM INTO ?", (str(destination),))


def iter_cursor(cursor, batch_size: int = 1000):
    """Stream rows from *cursor* via ``fetchmany`` (libsql cursors are not iterable)."""
    while batch := cursor.fetchmany(batch_size):
        yield from batch


def chunks(values, size: int = 900):
    """Yield slices of *values* sized safely below SQLite's bound-parameter limit."""
    for start in range(0, len(values), size):
        yield values[start:start + size]


@contextmanager
def savepoint(conn: sqlite3.Connection):
    """Wrap writes or snapshot reads in a named SQLite savepoint."""
    conn.execute("SAVEPOINT dowse_edit")
    try:
        yield
    except BaseException:
        if conn.in_transaction:
            try:
                conn.execute("ROLLBACK TO dowse_edit")
                conn.execute("RELEASE dowse_edit")
            except (sqlite3.OperationalError, ValueError):
                # libsql reports SQLite errors as ValueError.
                pass
        raise
    else:
        conn.execute("RELEASE dowse_edit")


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
    return application_id == SNAPSHOT_ID


def create_tables(conn: sqlite3.Connection) -> None:
    """Initialize core documents, queries, lexical version metadata, and vector metadata tables."""
    if is_snapshot(conn):
        raise ValueError("Open this read-only generation with Snapshot.open(directory)")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS documents "
        "(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, "
        "text_field TEXT NOT NULL DEFAULT 'text', lang_field TEXT NOT NULL DEFAULT 'lang')"
    )
    doc_cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
    if "lang_field" not in doc_cols:
        conn.execute("ALTER TABLE documents ADD COLUMN lang_field TEXT NOT NULL DEFAULT 'lang'")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS queries "
        "(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, "
        "text_field TEXT NOT NULL DEFAULT 'text')"
    )
    conn.execute("CREATE TABLE IF NOT EXISTS dowse_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT OR IGNORE INTO dowse_meta (key, value) VALUES ('lexical_version', '0')")
    vectors.metadata(conn)
    conn.commit()


def lexical_config(conn) -> "str | None":
    if not table_exists(conn, "dowse_meta"):
        return None
    row = conn.execute("SELECT value FROM dowse_meta WHERE key = 'lexical_config'").fetchone()
    return row[0] if row is not None else None


def set_lexical_config(conn, config_json: str) -> None:
    conn.execute(
        "INSERT INTO dowse_meta (key, value) VALUES ('lexical_config', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (config_json,),
    )
    conn.commit()


def _has_lang_field_column(conn) -> bool:
    return any(row[1] == "lang_field" for row in conn.execute("PRAGMA table_info(documents)").fetchall())


def lexical_version(conn) -> int:
    row = conn.execute("SELECT value FROM dowse_meta WHERE key = 'lexical_version'").fetchone()
    return int(row[0]) if row is not None else 0


def bump_lexical_version(conn) -> int:
    next_version = lexical_version(conn) + 1
    conn.execute(
        "INSERT INTO dowse_meta (key, value) VALUES ('lexical_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(next_version),),
    )
    return next_version


def iter_document_texts(conn, decode_payload):
    """Stream ``(doc_id, indexed_text, doc_lang)`` tuples from ``documents`` for Tantivy builds/rebuilds."""
    if _has_lang_field_column(conn):
        cursor = conn.execute("SELECT id, payload, text_field, lang_field FROM documents")
        for doc_id, payload, field, lang_field in iter_cursor(cursor):
            decoded = decode_payload(payload)
            value = decoded.get(field)
            lang_value = decoded.get(lang_field) if lang_field else None
            yield doc_id, "" if value is None else str(value), None if lang_value is None else str(lang_value)
        return
    cursor = conn.execute("SELECT id, payload, text_field FROM documents")
    for doc_id, payload, field in iter_cursor(cursor):
        value = decode_payload(payload).get(field)
        yield doc_id, "" if value is None else str(value), None


def document_texts_for_ids(conn, doc_ids: "list[str]", decode_payload) -> "dict[str, tuple[dict, str, str | None]]":
    """Fetch decoded ``(payload_dict, indexed_text, doc_lang)`` for *doc_ids*."""
    result: dict[str, tuple[dict, str, "str | None"]] = {}
    unique_ids = list(dict.fromkeys(doc_ids))
    has_lang = _has_lang_field_column(conn)
    select = "SELECT id, payload, text_field, lang_field FROM documents" if has_lang else "SELECT id, payload, text_field FROM documents"
    for group in chunks(unique_ids):
        placeholders = ",".join("?" for _ in group)
        rows = conn.execute(f"{select} WHERE id IN ({placeholders})", group).fetchall()
        for row in rows:
            if has_lang:
                doc_id, payload, field, lang_field = row
            else:
                doc_id, payload, field = row
                lang_field = None
            decoded = decode_payload(payload)
            value = decoded.get(field)
            lang_value = decoded.get(lang_field) if lang_field else None
            result[doc_id] = (decoded, "" if value is None else str(value), None if lang_value is None else str(lang_value))
    return result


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
        rows = conn.execute(f"{select} WHERE rowid IN ({placeholders})", group).fetchall()
        if include_documents:
            for rowid, doc_id, payload in rows:
                result[rowid] = (doc_id, payload)
        else:
            result.update(rows)
    return result


def store_query_text_field(conn: sqlite3.Connection, field: str, ids) -> None:
    # Materialize list: libsql.Connection.executemany rejects generators.
    conn.executemany("UPDATE queries SET text_field=? WHERE id=?", [(field, query_id) for query_id in ids])


def stored_query_texts(
    conn: sqlite3.Connection,
    query_ids: "list[str]",
    decode_payload,
) -> "dict[str, str | None]":
    texts: dict[str, "str | None"] = {}
    for group in chunks(query_ids):
        placeholders = ",".join("?" for _ in group)
        rows = conn.execute(
            f"SELECT id, payload, text_field FROM queries WHERE id IN ({placeholders})", group
        ).fetchall()
        for query_id, payload, field in rows:
            value = decode_payload(payload).get(field)
            texts[query_id] = None if value is None else str(value)
    return texts
