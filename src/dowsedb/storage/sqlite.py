"""SQLite and libSQL schema setup, transactions, JSON decoding, and rowid lookups.

This module abstracts connection differences between `sqlite3` and `libsql`,
manages `BEGIN IMMEDIATE` and nested savepoints, maintains `dowse_meta` and
`dowse_vector_log` version counters, and provides chunked ID/rowid queries.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager, suppress
from functools import wraps
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import vectors

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

BACKENDS: tuple[str, ...] = ("sqlite", "libsql")
"""Supported database backend names for `connect` and `Index.open`."""
_REMOTE_SCHEMES = ("libsql://", "http://", "https://", "ws://", "wss://")
_CORE_TABLES = ("documents", "queries", "dowse_meta", "dowse_vector_log", "dowse_vectors")
_CORE_META_KEYS = ("index_id", "lexical_version", "vector_version", "vector_log_floor")
_LOG_BATCH_LIMIT = 2048
_LOG_WINDOW_VERSIONS = 512
_SAVEPOINT_SEQ = count(1)


def is_memory_db(db_path: str | Path | None) -> bool:
    """Return `True` when `db_path` refers to an in-memory SQLite database.

    Args:
        db_path (str | Path | None): Database path, URI, or `None`.

    Returns:
        bool: `True` for `":memory:"` and `file::memory:` URIs.
    """
    if db_path is None:
        return False
    raw = str(db_path)
    return raw == ":memory:" or raw.startswith("file::memory:")


def is_remote_db(db_path: str | Path | None) -> bool:
    """Return `True` when `db_path` is a remote `libsql` URL.

    Args:
        db_path (str | Path | None): Database path, URL, or `None`.

    Returns:
        bool: `True` for `libsql://`, `http(s)://`, and `ws(s)://` URLs.
    """
    if db_path is None:
        return False
    return str(db_path).lower().startswith(_REMOTE_SCHEMES)


def sidecar_root(db_path: str | Path | None, cache_dir: str | Path | None = None) -> Path | None:
    """Return the rebuildable sidecar directory (`<db>.dowse` or `cache_dir`).

    Args:
        db_path (str | Path | None): Database file path, URI, URL, or `None`.
        cache_dir (str | Path | None): Optional sidecar directory override.

    Returns:
        Path | None: Resolved sidecar root directory, or `None` for in-memory
            or uncached remote databases.

    Raises:
        ValueError: If `cache_dir` is given with an in-memory database.
    """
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
    **connect_kwargs: Any,
) -> Any:
    """Open a SQLite or `libsql` database connection.

    Args:
        db_path (str | Path): Local file path, `":memory:"`, or remote URL.
        backend (str): Backend name (`"sqlite"` or `"libsql"`).
        readonly (bool): Open local databases with `?mode=ro`.
        **connect_kwargs (Any): Extra keyword arguments forwarded to
            `sqlite3.connect` or `libsql.connect`.

    Returns:
        Any: Opened DB-API connection object.

    Raises:
        ValueError: If `backend` is not in `BACKENDS`.
        ImportError: If `backend="libsql"` and `libsql` is not installed.
        sqlite3.Error: If the database connection fails.
    """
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
    """Return `True` when `exc` signals a closed `sqlite3` or `libsql` handle.

    Args:
        exc (BaseException): Exception caught from a connection call.

    Returns:
        bool: `True` when `exc` indicates a closed or cross-thread connection.
    """
    if isinstance(exc, sqlite3.ProgrammingError):
        msg = str(exc).lower()
        return "closed" in msg or "same thread" in msg
    return type(exc).__name__ == "PanicException" and type(exc).__module__ == "pyo3_runtime"


def conn_in_transaction(conn: Any) -> bool | None:
    """Return `conn.in_transaction`, or `None` if `conn` is closed or unusable.

    Args:
        conn (Any): Database connection handle.

    Returns:
        bool | None: Transaction state, or `None` on closed-connection errors.
    """
    try:
        return bool(conn.in_transaction)
    except BaseException as exc:
        if is_closed_connection_error(exc):
            return None
        raise


def configure_wal(conn: Any) -> None:
    """Enable SQLite WAL journaling and `synchronous=NORMAL` on `conn`.

    Args:
        conn (Any): Writable SQLite or `libsql` connection.
    """
    mode = conn.execute("PRAGMA journal_mode").fetchone()
    if mode is None or str(mode[0]).lower() != "wal":
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")


def total_changes(conn: Any) -> int:
    """Return cumulative row modifications for `conn`.

    Args:
        conn (Any): Active SQLite or `libsql` connection.

    Returns:
        int: Total number of rows modified on `conn`.
    """
    changes = getattr(conn, "total_changes", None)
    if changes is not None:
        return changes
    return conn.execute("SELECT total_changes()").fetchone()[0]


def connection_stamp(conn: Any) -> tuple[int, int]:
    """Return `(data_version, total_changes)` for cache staleness checks.

    Args:
        conn (Any): Active SQLite or `libsql` connection.

    Returns:
        tuple[int, int]: `(PRAGMA data_version, total_changes)` pair.
    """
    changes = getattr(conn, "total_changes", None)
    if changes is not None:
        (data_version,) = conn.execute("PRAGMA data_version").fetchone()
        return data_version, changes
    return conn.execute(
        "SELECT (SELECT data_version FROM pragma_data_version), total_changes()"
    ).fetchone()


def iter_cursor(cursor: Any, batch_size: int = 1000) -> Iterator[Any]:
    """Stream rows from `cursor` via `fetchmany`.

    Works uniformly with `sqlite3` and `libsql` cursors.

    Args:
        cursor (Any): Executed DB-API cursor.
        batch_size (int): Number of rows fetched per `fetchmany` call.

    Yields:
        Any: Each row tuple returned by `cursor`.
    """
    while batch := cursor.fetchmany(batch_size):
        yield from batch


def chunks(values: Sequence[Any], size: int = 900) -> Iterator[Sequence[Any]]:
    """Yield slices of `values` below SQLite's bound-parameter limit.

    Args:
        values (Sequence[Any]): Sequence to split into slices.
        size (int): Maximum slice length (default `900`).

    Yields:
        Sequence[Any]: Consecutive slices of `values`.
    """
    for start in range(0, len(values), size):
        yield values[start : start + size]


@contextmanager
def savepoint(conn: sqlite3.Connection, *, immediate: bool = False) -> Iterator[None]:
    """Wrap writes or snapshot reads in a transaction or nested savepoint.

    When `immediate=True` and `conn` is not inside a transaction, runs
    `BEGIN IMMEDIATE` so concurrent writers wait on `busy_timeout` instead of
    failing on lock upgrades. Nested calls always use named SQLite savepoints
    and never commit a caller's outer transaction.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        immediate (bool): Use `BEGIN IMMEDIATE` for top-level write scopes.

    Yields:
        None: Control inside the transaction or savepoint scope.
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


def read_transaction(method: Callable[..., Any]) -> Callable[..., Any]:
    """Decorate an `Index` read method with a consistent snapshot scope.

    When `self.conn` is not inside a caller transaction, opens a read savepoint
    and marks `self._committed_read = True`. Inside an active caller
    transaction, opens an uncommitted lexical snapshot scope so uncommitted
    edits remain visible without mutating sidecars.

    Args:
        method (Callable[..., Any]): `Index` method to wrap.

    Returns:
        Callable[..., Any]: Wrapped read method.
    """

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


def json_decoder() -> Callable[[Any], Any]:
    """Return a fast `msgspec` JSON decoder, falling back to `json.loads`.

    Returns:
        Callable[[Any], Any]: Callable accepting a JSON string or bytes payload
            and returning the decoded Python value.
    """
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
    """Return `True` if a table named `name` exists in `sqlite_master`.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        name (str): Table name to check.

    Returns:
        bool: `True` when the table exists.
    """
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
    """Create core `documents`, `queries`, metadata, and vector log tables.

    Also adds the `lang_field` column to older `documents` tables and seeds
    default metadata keys (`index_id`, `lexical_version`, `vector_version`,
    `vector_log_floor`).

    Args:
        conn (sqlite3.Connection): Writable SQLite or `libsql` connection.
    """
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


def lexical_config(conn: Any) -> str | None:
    """Return the stored JSON lexical configuration, or `None` if absent.

    Args:
        conn (Any): Active SQLite or `libsql` connection.

    Returns:
        str | None: Raw JSON string from `dowse_meta`, or `None`.
    """
    if not table_exists(conn, "dowse_meta"):
        return None
    row = conn.execute("SELECT value FROM dowse_meta WHERE key = 'lexical_config'").fetchone()
    return row[0] if row is not None else None


def set_lexical_config(conn: Any, config_json: str, *, overwrite: bool = True) -> None:
    """Persist the serialized lexical configuration in `dowse_meta`.

    Args:
        conn (Any): Writable SQLite or `libsql` connection.
        config_json (str): Serialized `LexicalConfig` JSON string.
        overwrite (bool): Update existing configuration when `True`; insert
            only if absent when `False`.
    """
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


def index_id(conn: Any) -> str:
    """Return the unique identifier stored in `dowse_meta`, or `""` if missing.

    Args:
        conn (Any): Active SQLite or `libsql` connection.

    Returns:
        str: Hex UUID string identifying this database.
    """
    if not table_exists(conn, "dowse_meta"):
        return ""
    row = conn.execute("SELECT value FROM dowse_meta WHERE key = 'index_id'").fetchone()
    return row[0] if row is not None else ""


def lexical_version(conn: Any) -> int:
    """Return the current `lexical_version` counter from `dowse_meta`.

    Args:
        conn (Any): Active SQLite or `libsql` connection.

    Returns:
        int: Monotonic lexical revision counter (`0` if unset).
    """
    return _meta_int(conn, "lexical_version", 0)


def bump_lexical_version(conn: Any) -> int:
    """Increment `lexical_version` inside the active transaction and return it.

    Args:
        conn (Any): Writable SQLite or `libsql` connection.

    Returns:
        int: New lexical revision number.
    """
    next_version = lexical_version(conn) + 1
    _set_meta(conn, "lexical_version", str(next_version))
    return next_version


def vector_version(conn: Any) -> int:
    """Return the current `vector_version` counter from `dowse_meta`.

    Args:
        conn (Any): Active SQLite or `libsql` connection.

    Returns:
        int: Monotonic vector revision counter (`0` if unset).
    """
    return _meta_int(conn, "vector_version", 0)


def vector_log_floor(conn: Any) -> int:
    """Return the oldest pruned `dowse_vector_log` version floor.

    Args:
        conn (Any): Active SQLite or `libsql` connection.

    Returns:
        int: Floor version below which incremental vector deltas are unavailable.
    """
    return _meta_int(conn, "vector_log_floor", 0)


def record_vector_changes(conn: Any, rowids: Iterable[int]) -> int:
    """Bump `vector_version` and log changed document rowids in the active transaction.

    Large batches exceeding the delta log limit write a rebuild sentinel (`-1`)
    and advance `vector_log_floor`.

    Args:
        conn (Any): Writable SQLite or `libsql` connection.
        rowids (Iterable[int]): Document rowids inserted, updated, or cleared.

    Returns:
        int: New vector revision number.
    """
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
    conn: Any, base_version: int, current_version: int, max_rows: int
) -> list[int] | None:
    """Return modified document rowids in `(base_version, current_version]`.

    Returns `None` when the change log is missing, truncated past
    `base_version`, contains a full-rebuild sentinel, or exceeds `max_rows`.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
        base_version (int): Vector sidecar base version.
        current_version (int): Current database `vector_version`.
        max_rows (int): Maximum number of changed rowids allowed in a delta.

    Returns:
        list[int] | None: Distinct modified rowids, or `None` if a rebuild is
            required.
    """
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


def iter_document_texts(
    conn: Any, decode_payload: Callable[[Any], dict[str, Any]]
) -> Iterator[tuple[str, str, str | None]]:
    """Stream `(doc_id, indexed_text, doc_lang)` tuples for Tantivy builds.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
        decode_payload (Callable[[Any], dict[str, Any]]): JSON payload decoder.

    Yields:
        tuple[str, str, str | None]: Document ID, indexed text string, and
            optional language tag.
    """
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


def document_metadata_row(
    conn: Any, doc_id: str, decode_payload: Callable[[Any], dict[str, Any]]
) -> tuple[dict[str, Any], str, str]:
    """Fetch `(payload_dict, text_field, lang_field)` for one document ID.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
        doc_id (str): External document ID.
        decode_payload (Callable[[Any], dict[str, Any]]): JSON payload decoder.

    Returns:
        tuple[dict[str, Any], str, str]: Decoded payload, stored `text_field`,
            and stored `lang_field` (`""` on legacy schemas).

    Raises:
        KeyError: If `doc_id` does not exist in `documents`.
    """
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
    conn: Any, doc_ids: list[str], decode_payload: Callable[[Any], dict[str, Any]]
) -> dict[str, tuple[dict[str, Any], str, str | None]]:
    """Fetch decoded `(payload_dict, indexed_text, doc_lang)` for `doc_ids`.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
        doc_ids (list[str]): External document IDs to load.
        decode_payload (Callable[[Any], dict[str, Any]]): JSON payload decoder.

    Returns:
        dict[str, tuple[dict[str, Any], str, str | None]]: Mapping from found
            document ID to `(payload_dict, text, doc_lang)`.
    """
    result: dict[str, tuple[dict[str, Any], str, str | None]] = {}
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
    """Map external IDs in `collection` to their SQLite `rowid` values.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        collection (str): Table name (`"documents"` or `"queries"`).
        ids (list[str]): External IDs to look up.

    Returns:
        dict[str, int]: Mapping `{id: rowid}` for matching rows.
    """
    string_ids = [str(item_id) for item_id in ids]
    rowids: dict[str, int] = {}
    for group in chunks(string_ids):
        placeholders = ",".join("?" for _ in group)
        cursor = conn.execute(
            f"SELECT id, rowid FROM {collection} WHERE id IN ({placeholders})", group
        )
        rowids.update(cursor.fetchall())
    return rowids


def documents_for_rowids(
    conn: sqlite3.Connection, rowids: Sequence[int], include_documents: bool
) -> dict[int, Any]:
    """Look up document IDs (and optional raw payloads) by SQLite `rowid`.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        rowids (Sequence[int]): Document rowids to fetch.
        include_documents (bool): Return `{rowid: (id, payload_json)}` when
            `True`, or `{rowid: id}` when `False`.

    Returns:
        dict[int, Any]: Rowid lookup map.
    """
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


def store_query_text_field(conn: sqlite3.Connection, field: str, ids: Iterable[str]) -> None:
    """Record the `text_field` name used for each stored query ID.

    Args:
        conn (sqlite3.Connection): Writable SQLite or `libsql` connection.
        field (str): Text field key stored in each query payload.
        ids (Iterable[str]): Query IDs to update.
    """
    # Materialize list: libsql.Connection.executemany rejects generators.
    conn.executemany(
        "UPDATE queries SET text_field=? WHERE id=?", [(field, query_id) for query_id in ids]
    )


def stored_query_texts(
    conn: sqlite3.Connection,
    query_ids: list[str],
    decode_payload: Callable[[Any], dict[str, Any]],
) -> dict[str, str | None]:
    """Fetch stored query text strings for `query_ids`.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        query_ids (list[str]): Stored query IDs to read.
        decode_payload (Callable[[Any], dict[str, Any]]): JSON payload decoder.

    Returns:
        dict[str, str | None]: Mapping `{query_id: text_or_none}`.
    """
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
