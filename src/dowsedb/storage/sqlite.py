"""SQLite schema setup, transaction helpers, JSON decoding, and rowid lookups."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager, suppress
from functools import wraps
from itertools import count
from pathlib import Path

from . import vectors

BACKENDS = ("sqlite", "libsql")
_REMOTE_SCHEMES = ("libsql://", "http://", "https://", "ws://", "wss://")
_CORE_TABLES = ("documents", "queries", "dowse_meta", "dowse_vector_log", "dowse_vectors")
_CORE_META_KEYS = ("index_id", "lexical_version", "vector_version", "vector_log_floor")
_LOG_BATCH_LIMIT = 2048
_LOG_WINDOW_VERSIONS = 512
_SAVEPOINT_SEQ = count(1)


def is_memory_db(db_path: str | Path | None) -> bool:
    """Return True when *db_path* refers to an in-memory SQLite database."""
    if db_path is None:
        return False
    raw = str(db_path)
    return raw == ":memory:" or raw.startswith("file::memory:")


def is_remote_db(db_path: str | Path | None) -> bool:
    """Return True when *db_path* is a remote libSQL URL rather than a local filesystem path."""
    if db_path is None:
        return False
    return str(db_path).lower().startswith(_REMOTE_SCHEMES)


def sidecar_root(db_path: str | Path | None, cache_dir: str | Path | None = None) -> Path | None:
    """Return the unified rebuildable sidecar directory (``<db>.dowse`` or *cache_dir*), or ``None``."""
    if is_memory_db(db_path):
        if cache_dir is not None:
            raise ValueError("cache_dir cannot be used with an in-memory database")
        return None
    if cache_dir is not None:
        return Path(cache_dir).resolve()
    if db_path is None or not str(db_path) or is_remote_db(db_path):
        return None
    return Path(f"{db_path}.dowse").resolve()


def connect(
    db_path: str | Path,
    *,
    backend: str = "sqlite",
    readonly: bool = False,
    **connect_kwargs,
):
    """Open a SQLite or opt-in libSQL database connection."""
    if backend == "sqlite":
        if readonly:
            uri = Path(db_path).resolve().as_uri() + "?mode=ro"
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
        if readonly and not is_remote_db(db_path):
            target = Path(db_path).resolve().as_uri() + "?mode=ro"
        else:
            target = str(db_path)
        return libsql.connect(target, **connect_kwargs)
    raise ValueError(f"Unknown backend {backend!r}; expected one of {BACKENDS}")


def is_closed_connection_error(exc: BaseException) -> bool:
    """Return True when *exc* indicates an already-closed sqlite3 or libsql connection."""
    if isinstance(exc, sqlite3.ProgrammingError):
        msg = str(exc).lower()
        return "closed" in msg or "same thread" in msg
    return type(exc).__name__ == "PanicException" and type(exc).__module__ == "pyo3_runtime"


def conn_in_transaction(conn) -> bool | None:
    """Return ``conn.in_transaction``, or ``None`` if *conn* is closed or unusable."""
    try:
        return bool(conn.in_transaction)
    except BaseException as exc:
        if is_closed_connection_error(exc):
            return None
        raise


def configure_wal(conn) -> None:
    """Enable WAL journaling and ``synchronous=NORMAL`` for faster concurrent writes."""
    mode = conn.execute("PRAGMA journal_mode").fetchone()
    if mode is None or str(mode[0]).lower() != "wal":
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
        (data_version,) = conn.execute("PRAGMA data_version").fetchone()
        return data_version, changes
    return conn.execute(
        "SELECT (SELECT data_version FROM pragma_data_version), total_changes()"
    ).fetchone()


def iter_cursor(cursor, batch_size: int = 1000):
    """Stream rows from *cursor* via ``fetchmany`` (libsql cursors are not iterable)."""
    while batch := cursor.fetchmany(batch_size):
        yield from batch


def chunks(values, size: int = 900):
    """Yield slices of *values* sized safely below SQLite's bound-parameter limit."""
    for start in range(0, len(values), size):
        yield values[start : start + size]


@contextmanager
def savepoint(conn: sqlite3.Connection, *, immediate: bool = False):
    """Wrap writes or snapshot reads in a transaction or nested SQLite savepoint.

    When *immediate* is True and *conn* is not already in a transaction, uses
    ``BEGIN IMMEDIATE`` so concurrent writers wait via ``busy_timeout`` instead
    of failing with ``SQLITE_BUSY_SNAPSHOT`` on read-to-write lock upgrades.
    """
    if immediate and not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            if conn.in_transaction:
                with suppress(sqlite3.OperationalError, ValueError):
                    conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")
        return

    name = f"dowse_sp_{next(_SAVEPOINT_SEQ)}"
    conn.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException:
        if conn.in_transaction:
            try:
                conn.execute(f"ROLLBACK TO {name}")
                conn.execute(f"RELEASE {name}")
            except (sqlite3.OperationalError, ValueError):
                # libsql reports SQLite errors as ValueError.
                pass
        raise
    else:
        conn.execute(f"RELEASE {name}")


def read_transaction(method):
    """Run an Index method inside a consistent committed-read savepoint when not already in a transaction."""

    @wraps(method)
    def read(self, *args, **kwargs):
        if self.conn.in_transaction:
            if self._committed_read:
                return method(self, *args, **kwargs)
            with self._lexical.uncommitted_read_scope():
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
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        is not None
    )


def _schema_ready(conn) -> bool:
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?,?,?,?,?)",
            _CORE_TABLES,
        ).fetchall()
    }
    if len(tables) != len(_CORE_TABLES) or not _has_lang_field_column(conn):
        return False
    meta_keys = {
        row[0]
        for row in conn.execute(
            "SELECT key FROM dowse_meta WHERE key IN (?,?,?,?)",
            _CORE_META_KEYS,
        ).fetchall()
    }
    return len(meta_keys) == len(_CORE_META_KEYS)


def create_tables(conn: sqlite3.Connection) -> None:
    """Initialize core documents, queries, version metadata, vector log, and vector metadata tables."""
    if _schema_ready(conn):
        return
    need_lang_col = table_exists(conn, "documents") and not _has_lang_field_column(conn)
    with savepoint(conn, immediate=True):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS documents "
            "(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, "
            "text_field TEXT NOT NULL DEFAULT 'text', lang_field TEXT NOT NULL DEFAULT 'lang')"
        )
        if need_lang_col:
            conn.execute("ALTER TABLE documents ADD COLUMN lang_field TEXT NOT NULL DEFAULT 'lang'")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS queries "
            "(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, "
            "text_field TEXT NOT NULL DEFAULT 'text')"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS dowse_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO dowse_meta (key, value) VALUES ('index_id', ?)",
            (uuid.uuid4().hex,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO dowse_meta (key, value) VALUES ('lexical_version', '0')"
        )
        conn.execute("INSERT OR IGNORE INTO dowse_meta (key, value) VALUES ('vector_version', '0')")
        conn.execute(
            "INSERT OR IGNORE INTO dowse_meta (key, value) VALUES ('vector_log_floor', '0')"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS dowse_vector_log "
            "(version INTEGER NOT NULL, rowid INTEGER NOT NULL, PRIMARY KEY (version, rowid))"
        )
        vectors.metadata(conn)


def lexical_config(conn) -> str | None:
    if not table_exists(conn, "dowse_meta"):
        return None
    row = conn.execute("SELECT value FROM dowse_meta WHERE key = 'lexical_config'").fetchone()
    return row[0] if row is not None else None


def set_lexical_config(conn, config_json: str, *, overwrite: bool = True) -> None:
    with savepoint(conn, immediate=True):
        if overwrite:
            conn.execute(
                "INSERT INTO dowse_meta (key, value) VALUES ('lexical_config', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (config_json,),
            )
        else:
            conn.execute(
                "INSERT OR IGNORE INTO dowse_meta (key, value) VALUES ('lexical_config', ?)",
                (config_json,),
            )


def _has_lang_field_column(conn) -> bool:
    return any(
        row[1] == "lang_field" for row in conn.execute("PRAGMA table_info(documents)").fetchall()
    )


def _meta_int(conn, key: str, default: int = 0) -> int:
    if not table_exists(conn, "dowse_meta"):
        return default
    row = conn.execute("SELECT value FROM dowse_meta WHERE key = ?", (key,)).fetchone()
    return int(row[0]) if row is not None else default


def _set_meta(conn, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO dowse_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def index_id(conn) -> str:
    if not table_exists(conn, "dowse_meta"):
        return ""
    row = conn.execute("SELECT value FROM dowse_meta WHERE key = 'index_id'").fetchone()
    return row[0] if row is not None else ""


def lexical_version(conn) -> int:
    return _meta_int(conn, "lexical_version", 0)


def bump_lexical_version(conn) -> int:
    next_version = lexical_version(conn) + 1
    _set_meta(conn, "lexical_version", str(next_version))
    return next_version


def vector_version(conn) -> int:
    return _meta_int(conn, "vector_version", 0)


def vector_log_floor(conn) -> int:
    return _meta_int(conn, "vector_log_floor", 0)


def record_vector_changes(conn, rowids) -> int:
    """Bump ``vector_version`` and log affected document rowids inside the active transaction."""
    next_version = vector_version(conn) + 1
    _set_meta(conn, "vector_version", str(next_version))
    unique_rowids = list(dict.fromkeys(int(rowid) for rowid in rowids))
    if len(unique_rowids) > _LOG_BATCH_LIMIT:
        conn.execute("DELETE FROM dowse_vector_log WHERE version < ?", (next_version,))
        conn.execute(
            "INSERT OR REPLACE INTO dowse_vector_log (version, rowid) VALUES (?, -1)",
            (next_version,),
        )
        _set_meta(conn, "vector_log_floor", str(next_version))
        return next_version
    conn.executemany(
        "INSERT OR IGNORE INTO dowse_vector_log (version, rowid) VALUES (?, ?)",
        [(next_version, rowid) for rowid in unique_rowids],
    )
    if next_version > _LOG_WINDOW_VERSIONS and next_version % 64 == 0:
        cutoff = next_version - _LOG_WINDOW_VERSIONS
        conn.execute("DELETE FROM dowse_vector_log WHERE version <= ?", (cutoff,))
        _set_meta(conn, "vector_log_floor", str(max(vector_log_floor(conn), cutoff)))
    return next_version


def vector_delta_rowids(
    conn, base_version: int, current_version: int, max_rows: int
) -> list[int] | None:
    """Return distinct modified rowids in ``(base_version, current_version]``, or ``None`` if rebuild needed."""
    if base_version == current_version:
        return []
    if base_version > current_version or not table_exists(conn, "dowse_vector_log"):
        return None
    if base_version < vector_log_floor(conn):
        return None
    rows = conn.execute(
        "SELECT DISTINCT rowid FROM dowse_vector_log WHERE version > ? AND version <= ? LIMIT ?",
        (base_version, current_version, max_rows + 2),
    ).fetchall()
    if len(rows) > max_rows:
        return None
    result: list[int] = []
    for (rowid,) in rows:
        if rowid < 0:
            return None
        result.append(int(rowid))
    return result


def iter_document_texts(conn, decode_payload):
    """Stream ``(doc_id, indexed_text, doc_lang)`` tuples from ``documents`` for Tantivy builds/rebuilds."""
    if _has_lang_field_column(conn):
        cursor = conn.execute("SELECT id, payload, text_field, lang_field FROM documents")
        for doc_id, payload, field, lang_field in iter_cursor(cursor):
            decoded = decode_payload(payload)
            value = decoded.get(field)
            lang_value = decoded.get(lang_field) if lang_field else None
            yield (
                doc_id,
                "" if value is None else str(value),
                None if lang_value is None else str(lang_value),
            )
        return
    cursor = conn.execute("SELECT id, payload, text_field FROM documents")
    for doc_id, payload, field in iter_cursor(cursor):
        value = decode_payload(payload).get(field)
        yield doc_id, "" if value is None else str(value), None


def document_metadata_row(conn, doc_id: str, decode_payload) -> tuple[dict, str, str]:
    """Fetch ``(payload_dict, text_field, lang_field)`` for *doc_id*, raising ``KeyError`` if absent."""
    if _has_lang_field_column(conn):
        row = conn.execute(
            "SELECT payload, text_field, lang_field FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        return decode_payload(row[0]), row[1], row[2]
    row = conn.execute(
        "SELECT payload, text_field FROM documents WHERE id = ?", (doc_id,)
    ).fetchone()
    if row is None:
        raise KeyError(doc_id)
    return decode_payload(row[0]), row[1], ""


def document_texts_for_ids(
    conn, doc_ids: list[str], decode_payload
) -> dict[str, tuple[dict, str, str | None]]:
    """Fetch decoded ``(payload_dict, indexed_text, doc_lang)`` for *doc_ids*."""
    result: dict[str, tuple[dict, str, str | None]] = {}
    unique_ids = list(dict.fromkeys(doc_ids))
    has_lang = _has_lang_field_column(conn)
    select = (
        "SELECT id, payload, text_field, lang_field FROM documents"
        if has_lang
        else "SELECT id, payload, text_field FROM documents"
    )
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
            result[doc_id] = (
                decoded,
                "" if value is None else str(value),
                None if lang_value is None else str(lang_value),
            )
    return result


def rowids_for_ids(conn: sqlite3.Connection, collection: str, ids: list[str]) -> dict[str, int]:
    string_ids = [str(item_id) for item_id in ids]
    rowids: dict[str, int] = {}
    for group in chunks(string_ids):
        placeholders = ",".join("?" for _ in group)
        cursor = conn.execute(
            f"SELECT id, rowid FROM {collection} WHERE id IN ({placeholders})", group
        )
        rowids.update(cursor.fetchall())
    return rowids


def documents_for_rowids(conn: sqlite3.Connection, rowids, include_documents: bool):
    unique_rowids = list(dict.fromkeys(rowids))
    result = {}
    if not unique_rowids:
        return result
    select = (
        "SELECT rowid, id, payload FROM documents"
        if include_documents
        else "SELECT rowid, id FROM documents"
    )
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
    conn.executemany(
        "UPDATE queries SET text_field=? WHERE id=?", [(field, query_id) for query_id in ids]
    )


def stored_query_texts(
    conn: sqlite3.Connection,
    query_ids: list[str],
    decode_payload,
) -> dict[str, str | None]:
    texts: dict[str, str | None] = {}
    for group in chunks(query_ids):
        placeholders = ",".join("?" for _ in group)
        rows = conn.execute(
            f"SELECT id, payload, text_field FROM queries WHERE id IN ({placeholders})", group
        ).fetchall()
        for query_id, payload, field in rows:
            value = decode_payload(payload).get(field)
            texts[query_id] = None if value is None else str(value)
    return texts
