"""Detect and convert earlier on-disk ScryDB layouts to user_version = 1."""
from __future__ import annotations

import errno
import os
import re
import sqlite3
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import vectors as _storage

VERSION = 1
SNAPSHOT_ID = 0x53435253  # SCRS
_COLLECTIONS = ("documents", "queries")
_PRECISIONS = {"binary": "bit", "int8": "int8", "float": "float"}
_VECTOR_TABLES = {f"vec_{c}_{p}" for c in _COLLECTIONS for p in _PRECISIONS}
_OLD_BLOBS = {
    "embeddings": ("documents", "binary"),
    "embeddings_full": ("documents", "float"),
    "query_embeddings": ("queries", "binary"),
    "query_embeddings_full": ("queries", "float"),
}
_LEGACY_TABLES = set(_COLLECTIONS) | {"documents_fts", "scry_vectors"} | _VECTOR_TABLES | _OLD_BLOBS.keys()


class MigrationRequiredError(ValueError):
    """The on-disk layout must be converted before this index can be opened."""


def _version(conn) -> int:
    version, = conn.execute("PRAGMA user_version").fetchone()
    if version not in (0, VERSION):
        raise ValueError(f"Unsupported ScryDB index version {version}")
    return version


def mark(conn) -> None:
    if not _version(conn):
        conn.execute(f"PRAGMA user_version={VERSION}")


def check(conn, path) -> None:
    if _version(conn) == VERSION:
        return
    names = {name for name, in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    app_id, = conn.execute("PRAGMA application_id").fetchone()
    if app_id == SNAPSHOT_ID or not names.isdisjoint(_LEGACY_TABLES):
        raise MigrationRequiredError(
            f"This index requires migration. Open the file returned by Index.migrate({str(path)!r})."
        )


def _detach_virtual_tables(db):
    """Unregister storage-less vec0 virtual table definitions on the private backup."""
    tables = []
    rows = db.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND rootpage=0")
    for name, sql in rows:
        if not sql or not re.search(r"\bUSING\s+vec0\b", sql, re.I):
            continue
        match = re.fullmatch(r"vec_(documents|queries)_(binary|int8|float)", name)
        declaration = re.search(
            r"\bembedding\s+(bit|int8|float)\[(\d+)\](?:\s+distance_metric=cosine)?\s*\)\s*$", sql, re.I
        )
        if not match or not declaration or _PRECISIONS[match[2]] != declaration[1].lower():
            raise ValueError(f"Unsupported legacy vector table {name!r}")
        tables.append((name, match[2], int(declaration[2])))
    if tables:
        cookie, = db.execute("PRAGMA schema_version").fetchone()
        db.execute("PRAGMA writable_schema=ON")
        db.executemany(
            "DELETE FROM sqlite_master WHERE name=? AND type='table' AND rootpage=0",
            [(name,) for name, _, _ in tables],
        )
        db.execute(f"PRAGMA schema_version={cookie + 1}")
        db.execute("PRAGMA writable_schema=OFF")
    return tables


def _chunk_rows(db, name, width):
    slots = db.execute(f"SELECT chunk_id,chunk_offset,rowid FROM {name}_rowids ORDER BY chunk_id,chunk_offset")
    for chunk, entries in groupby(slots, key=itemgetter(0)):
        row = db.execute(f"SELECT vectors FROM {name}_vector_chunks00 WHERE rowid=?", (chunk,)).fetchone()
        if row is None:
            raise sqlite3.IntegrityError(f"Missing vector chunk in {name}")
        data = memoryview(row[0])
        for _, offset, rowid in entries:
            if offset is None or offset < 0:
                raise sqlite3.IntegrityError(f"Invalid vector slot in {name}")
            start = offset * width
            yield rowid, data[start:start + width]


def _restore_chunks(db, name, precision, dim):
    width = _storage.byte_size(precision, dim)
    db.execute(f"CREATE TEMP TABLE scry_copy(id INTEGER PRIMARY KEY, v BLOB NOT NULL CHECK(length(v)={width}))")
    db.executemany("INSERT INTO temp.scry_copy VALUES(?,?)", _chunk_rows(db, name, width))
    for suffix in ("rowids", "vector_chunks00", "chunks", "info"):
        db.execute(f"DROP TABLE IF EXISTS {name}_{suffix}")
    _storage.create(db, name, precision, dim)
    db.execute(f"INSERT INTO {name}(rowid,embedding) SELECT id,v FROM temp.scry_copy ORDER BY id")
    db.execute("DROP TABLE temp.scry_copy")


def _restore_blobs(db, old, collection, precision):
    if db.execute(f"SELECT 1 FROM {old} WHERE embedding IS NULL LIMIT 1").fetchone():
        raise ValueError(f"Null embedding in legacy table {old}")
    row = db.execute(f"SELECT length(embedding) FROM {old} LIMIT 1").fetchone()
    if row:
        nbytes = row[0]
        if nbytes <= 0 or (precision == "float" and nbytes % 4 != 0):
            raise ValueError(f"Invalid embedding byte length {nbytes} in legacy table {old}")
        dim = nbytes * 8 if precision == "binary" else nbytes // 4
        new = f"vec_{collection}_{precision}"
        _storage.create(db, new, precision, dim)
        # The original ubinary encoder packed the first component in the high bit.
        value = "scry_reverse_bits(v.embedding)" if precision == "binary" else "v.embedding"
        db.execute(
            f"INSERT INTO {new}(rowid,embedding) SELECT d.rowid,{value} FROM {old} v "
            f"JOIN {collection} d ON d.id=v.id"
        )
        if db.execute("SELECT changes()").fetchone() != db.execute(f"SELECT count(*) FROM {old}").fetchone():
            raise ValueError(f"Missing payload for an embedding in {old}")
    db.execute(f"DROP TABLE {old}")


def _rebuild_collection(db, table: str) -> None:
    """Introduce an explicit INTEGER PRIMARY KEY rowid while preserving every existing rowid."""
    cols = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
    has_text_field = table == "queries" and "text_field" in cols
    extra_def = ", text_field TEXT NOT NULL DEFAULT 'text'" if has_text_field else ""
    extra_col = ", text_field" if has_text_field else ""
    temp_name = f"scry_{table}_new"
    db.execute(
        f"CREATE TABLE {temp_name}("
        f"rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL{extra_def})"
    )
    db.execute(
        f"INSERT INTO {temp_name}(rowid, id, payload{extra_col}) "
        f"SELECT rowid, id, payload{extra_col} FROM {table} ORDER BY rowid"
    )
    db.execute(f"DROP TABLE {table}")
    db.execute(f"ALTER TABLE {temp_name} RENAME TO {table}")


def _rebuild_fts(db) -> None:
    """Align documents_fts.rowid with documents.rowid, rejecting ambiguous or orphan entries."""
    dup = db.execute("SELECT id FROM documents_fts GROUP BY id HAVING count(*) > 1 LIMIT 1").fetchone()
    if dup is not None:
        raise ValueError(f"Duplicate FTS entries for document ID {dup[0]!r}; cannot migrate unambiguously")
    orphan = db.execute(
        "SELECT f.id FROM documents_fts f LEFT JOIN documents d ON d.id = f.id WHERE d.id IS NULL LIMIT 1"
    ).fetchone()
    if orphan is not None:
        raise ValueError(f"Unmatched FTS entry for missing document ID {orphan[0]!r}")
    db.execute("CREATE VIRTUAL TABLE scry_fts_new USING fts5(id UNINDEXED, text, tokenize='porter')")
    db.execute(
        "INSERT INTO scry_fts_new(rowid, id, text) "
        "SELECT d.rowid, d.id, f.text FROM documents_fts f JOIN documents d ON d.id = f.id ORDER BY d.rowid"
    )
    db.execute("DROP TABLE documents_fts")
    db.execute("ALTER TABLE scry_fts_new RENAME TO documents_fts")


def _thaw_snapshot(db, names) -> None:
    if db.execute("PRAGMA application_id").fetchone()[0] != SNAPSHOT_ID:
        return
    for name in ("scry_snapshot_binary", "scry_snapshot_float", "scry_snapshot_int8"):
        db.execute(f"DROP TABLE IF EXISTS {name}")
    db.execute("PRAGMA application_id=0")


def _cleanup_legacy_helpers(db, names) -> None:
    for name in names:
        if name in ("scry_float_changes", "_sqliteai_vector") or name.startswith("vector0_"):
            db.execute(f'DROP TABLE IF EXISTS "{name}"')
    for event in ("INSERT", "DELETE", "UPDATE"):
        db.execute(f"DROP TRIGGER IF EXISTS scry_float_{event}")


def _validate_restore_layout(db, names, tables):
    if not set(_COLLECTIONS) <= names:
        raise ValueError("Expected a ScryDB database with documents and queries")
    old_blobs = names.intersection(_OLD_BLOBS)
    if old_blobs and (tables or names.intersection(_VECTOR_TABLES)):
        raise ValueError("Ambiguous database contains both pre-vec0 and vec0 vector tables")
    _storage.metadata(db)
    registered = {name for name, in db.execute("SELECT name FROM scry_vectors")}
    if names & _VECTOR_TABLES != registered & _VECTOR_TABLES:
        raise ValueError("The stored vector tables do not match the ScryDB index metadata")
    return old_blobs


def _restore_old_blobs(db, old_blobs) -> None:
    if not old_blobs:
        return
    reverse_bits = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))
    db.create_function("scry_reverse_bits", 1, lambda blob: blob.translate(reverse_bits))
    for old in sorted(old_blobs):
        _restore_blobs(db, old, *_OLD_BLOBS[old])


def _restore(db, tables) -> None:
    names = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    old_blobs = _validate_restore_layout(db, names, tables)
    if _version(db) == 0:
        for collection in _COLLECTIONS:
            _rebuild_collection(db, collection)
        if "documents_fts" in names:
            _rebuild_fts(db)
    for table in tables:
        _restore_chunks(db, *table)
    _restore_old_blobs(db, old_blobs)
    _thaw_snapshot(db, names)
    _cleanup_legacy_helpers(db, names)
    mark(db)
    if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
        raise sqlite3.IntegrityError("The converted database failed SQLite's integrity check")


def _publish_file(src: Path, target: Path) -> None:
    try:
        os.link(src, target)
    except FileExistsError:
        raise
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EACCES, errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        if target.exists():
            raise FileExistsError(target) from exc
        os.replace(src, target)


def migrate(source, destination=None) -> Path:
    """Convert a database or snapshot to a new writable file and return its path."""
    source = Path(source).absolute()
    target = Path(destination).absolute() if destination is not None else source.with_name(source.stem + ".migrated.db")
    if target.exists():
        raise FileExistsError(target)
    path = source / "index.sqlite" if source.is_dir() else source
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        copy = Path(tmp) / "index.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(copy)) as db, db:
                original.backup(db)
                _version(db)
                db.execute("PRAGMA journal_mode=DELETE")
                tables = _detach_virtual_tables(db)
        # Reopen to load the edited catalog before creating ordinary vector tables.
        with closing(sqlite3.connect(copy)) as db, db:
            _restore(db, tables)
        _publish_file(copy, target)
    return target
