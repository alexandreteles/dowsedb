"""Read earlier on-disk formats and publish a converted copy."""
import os
import re
import sqlite3
from contextlib import closing
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import _storage

VERSION = 1
SNAPSHOT_ID = 0x53435253  # SCRS
_COLLECTIONS = ("documents", "queries")
_PRECISIONS = {"binary": "bit", "int8": "int8", "float": "float"}
_VECTOR_TABLES = {f"vec_{c}_{p}" for c in _COLLECTIONS for p in _PRECISIONS}
_OLD_BLOBS = {"embeddings": ("documents", "binary"), "embeddings_full": ("documents", "float"),
              "query_embeddings": ("queries", "binary"), "query_embeddings_full": ("queries", "float")}


class MigrationRequiredError(ValueError):
    """The stored vectors must be converted before this index can be opened."""


def _version(conn):
    version, = conn.execute("PRAGMA user_version").fetchone()
    if version not in (0, VERSION):
        raise ValueError(f"Unsupported ScryDB index version {version}")
    return version


def mark(conn):
    if not _version(conn):
        conn.execute(f"PRAGMA user_version={VERSION}")


def check(conn, path):
    if _version(conn) == VERSION:
        return
    names = {name for name, in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    app_id, = conn.execute("PRAGMA application_id").fetchone()
    legacy = _VECTOR_TABLES | _OLD_BLOBS.keys() | {"scry_vectors"}
    if app_id == SNAPSHOT_ID or not names.isdisjoint(legacy):
        raise MigrationRequiredError(f"This index requires migration. Open the file returned by Index.migrate({str(path)!r}).")


def _detach_virtual_tables(db):
    """Unregister storage-less virtual table names on the private backup. Keep every data page."""
    tables = []
    rows = db.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND rootpage=0")
    for name, sql in rows:
        if not re.search(r"\bUSING\s+vec0\b", sql, re.I):
            continue
        match = re.fullmatch(r"vec_(documents|queries)_(binary|int8|float)", name)
        declaration = re.search(r"\bembedding\s+(bit|int8|float)\[(\d+)\](?:\s+distance_metric=cosine)?\s*\)\s*$", sql, re.I)
        if not match or not declaration or _PRECISIONS[match[2]] != declaration[1].lower():
            raise ValueError(f"Unsupported legacy vector table {name!r}")
        tables.append((name, match[2], int(declaration[2])))
    if tables:
        cookie, = db.execute("PRAGMA schema_version").fetchone()
        db.execute("PRAGMA writable_schema=ON")
        db.executemany("DELETE FROM sqlite_master WHERE name=? AND type='table' AND rootpage=0",
                       [(name,) for name, _, _ in tables])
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
    # Only the rowid map identifies live slots. Release the old pages before writing their replacement.
    db.executemany("INSERT INTO temp.scry_copy VALUES(?,?)", _chunk_rows(db, name, width))
    for suffix in ("rowids", "vector_chunks00", "chunks", "info"):
        db.execute(f"DROP TABLE IF EXISTS {name}_{suffix}")
    _storage.create(db, name, precision, dim)
    db.execute(f"INSERT INTO {name}(rowid,embedding) SELECT id,v FROM temp.scry_copy ORDER BY id")
    db.execute("DROP TABLE temp.scry_copy")


def _restore_blobs(db, old, collection, precision):
    size = db.execute(f"SELECT length(embedding) FROM {old} LIMIT 1").fetchone()
    if size:
        dim = size[0] * 8 if precision == "binary" else size[0] // 4
        new = f"vec_{collection}_{precision}"
        _storage.create(db, new, precision, dim)
        # The original ubinary encoder packed the first component in the high bit.
        value = "scry_reverse_bits(v.embedding)" if precision == "binary" else "v.embedding"
        db.execute(f"INSERT INTO {new}(rowid,embedding) SELECT d.rowid,{value} FROM {old} v "
                   f"JOIN {collection} d ON d.id=v.id")
        if db.execute("SELECT changes()").fetchone() != db.execute(f"SELECT count(*) FROM {old}").fetchone():
            raise ValueError(f"Missing payload for an embedding in {old}")
    db.execute(f"DROP TABLE {old}")


def _restore(db, tables):
    names = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not set(_COLLECTIONS) <= names:
        raise ValueError("Expected a ScryDB database with documents and queries")
    _storage.metadata(db)
    registered = {name for name, in db.execute("SELECT name FROM scry_vectors")}
    if names & _VECTOR_TABLES != registered & _VECTOR_TABLES:
        raise ValueError("The stored vector tables do not match the ScryDB index metadata")
    for table in tables:
        _restore_chunks(db, *table)
    reverse_bits = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))
    db.create_function("scry_reverse_bits", 1, lambda blob: blob.translate(reverse_bits))
    for old in names.intersection(_OLD_BLOBS):
        _restore_blobs(db, old, *_OLD_BLOBS[old])
    _thaw_snapshot(db, names)
    mark(db)
    if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
        raise sqlite3.IntegrityError("The converted database failed SQLite's integrity check")


def _thaw_snapshot(db, names):
    if db.execute("PRAGMA application_id").fetchone()[0] != SNAPSHOT_ID:
        return
    for name in ("scry_snapshot_v1", "scry_snapshot_binary", "scry_snapshot_float", "scry_snapshot_int8",
                 "vector0_scry_snapshot_binary_embedding", "vector0_vec_documents_binary_embedding"):
        db.execute(f"DROP TABLE IF EXISTS {name}")
    db.execute("DELETE FROM scry_vectors WHERE name='scry_snapshot_binary'")
    if "_sqliteai_vector" in names:
        db.execute("DELETE FROM _sqliteai_vector WHERE tblname IN ('vec_documents_binary','scry_snapshot_binary')")
    db.execute("PRAGMA application_id=0")


def migrate(source, destination=None):
    """Convert a database or snapshot to a new writable file and return its path."""
    source = Path(source).absolute()
    target = Path(destination).absolute() if destination is not None else source.with_name(source.stem + ".migrated.db")
    if target.exists():
        raise FileExistsError(target)
    path = source / "index.sqlite" if source.is_dir() else source
    with TemporaryDirectory(dir=target.parent) as tmp:
        copy = Path(tmp) / "index.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(copy)) as db, db:
                original.backup(db)
                _version(db)
                db.execute("PRAGMA journal_mode=DELETE")
                tables = _detach_virtual_tables(db)
        # Reopen to load the edited catalog before creating the ordinary vector tables.
        with closing(sqlite3.connect(copy)) as db, db:
            _restore(db, tables)
        os.link(copy, target)
    return target
