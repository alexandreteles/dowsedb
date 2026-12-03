"""SQLite layouts for writable vectors and their published copies."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib.resources import files
from pathlib import Path

from ._matrix import FloatMatrix, workspace


def enable(conn):
    library = files("sqlite_vector") / "binaries" / "vector"
    conn.enable_load_extension(True)
    try:
        conn.load_extension(str(library))
    finally:
        conn.enable_load_extension(False)
    conn.execute("CREATE TABLE IF NOT EXISTS scry_vectors(name TEXT PRIMARY KEY, dim INTEGER NOT NULL)")


def init(conn, table, precision, dim):
    kind, metric = {"binary": ("1BIT", "HAMMING"), "int8": ("INT8", "COSINE"),
                    "float": ("FLOAT32", "COSINE")}[precision]
    conn.execute("SELECT vector_init(?, 'embedding', ?)", (table, f"type={kind},distance={metric},dimension={dim}"))


def scan(conn, table, precision, dim, value, expr, k):
    init(conn, table, precision, dim)
    rows = conn.execute(f"SELECT rowid FROM vector_full_scan(?, 'embedding', {expr}, ?)", (table, value, k))
    return [rowid for rowid, in rows]


def byte_size(precision, dim):
    return {"float": dim * 4, "int8": dim, "binary": dim // 8}[precision]


def create(conn, table, precision, dim):
    size = byte_size(precision, dim)
    conn.execute(f"CREATE TABLE {table}(rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL "
                 f"CHECK(typeof(embedding)='blob' AND length(embedding)={size}))")
    conn.execute("INSERT INTO scry_vectors VALUES(?,?)", (table, dim))
    if table == "vec_documents_float":
        _track_float_writes(conn, table)


def _track_float_writes(conn, table):
    conn.execute("CREATE TABLE scry_float_changes(seq INTEGER PRIMARY KEY, id INTEGER NOT NULL)")
    keep = max(1, workspace(conn) // 16)  # Two integers per journal entry.
    for event, ids in (("INSERT", "(new.rowid)"), ("DELETE", "(old.rowid)"),
                       ("UPDATE", "(old.rowid),(new.rowid)")):
        conn.execute(f"CREATE TRIGGER scry_float_{event} AFTER {event} ON {table} BEGIN "
                     f"INSERT INTO scry_float_changes(id) VALUES {ids}; "
                     f"DELETE FROM scry_float_changes WHERE seq <= last_insert_rowid() - {keep}; END")


def copy_table(conn, table, create_destination):
    conn.execute(f"CREATE TEMP TABLE scry_copy AS SELECT rowid AS id, embedding FROM {table} ORDER BY rowid")
    conn.execute(f"DROP TABLE {table}")
    create_destination()
    conn.execute(f"INSERT INTO {table}(rowid,embedding) SELECT id,embedding FROM temp.scry_copy ORDER BY id")
    mismatch = conn.execute(f"SELECT 1 FROM temp.scry_copy AS s LEFT JOIN {table} AS v ON v.rowid=s.id "
                            "WHERE v.embedding IS NOT s.embedding LIMIT 1").fetchone()
    if mismatch:
        raise sqlite3.IntegrityError(f"Vector data changed during conversion of {table}")
    conn.execute("DROP TABLE temp.scry_copy")


_refreshes = ThreadPoolExecutor(max_workers=1)


def _read_committed(path, dim):
    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        version, = db.execute("SELECT max(seq) FROM scry_float_changes").fetchone()
        return version or 0, FloatMatrix.read(db, dim)


class LiveFloats:
    """Rescore changed row IDs against the current transaction, including replacements and deletions."""
    def __init__(self):
        self.first_read = True
        self.matrix = None
        self.version = 0
        self.work = 0
        self.pending = None

    def candidates(self, conn, dim, queries, k):
        if self.first_read:
            self.first_read = False
            if len(queries) == 1:
                return [scan(conn, "vec_documents_float", "float", dim, queries[0].tobytes(), "?", k)]
        dirty = self._changes(conn, dim, len(queries))
        # At most len(dirty) old winners can have changed. The SQL join drops deleted records.
        keys = self.matrix.nearest(queries, k + len(dirty), workspace(conn))
        return [list(dict.fromkeys(row + dirty)) for row in keys.tolist()]

    def _changes(self, conn, dim, query_count):
        oldest, newest = conn.execute("SELECT (SELECT min(seq) FROM scry_float_changes), "
                                      "(SELECT max(seq) FROM scry_float_changes)").fetchone()
        newest = newest or 0
        self._accept_refresh(newest)
        if self.matrix is None or self.version < (oldest or 1) - 1:
            self.matrix = FloatMatrix.read(conn, dim)
            self.version, self.work = newest, 0
        if self.version == newest:
            return []
        rows = conn.execute("SELECT DISTINCT id FROM scry_float_changes WHERE seq>?", (self.version,))
        dirty = [rowid for rowid, in rows]
        self.work += len(dirty) * query_count
        if self.pending is None and self.work > len(self.matrix.keys):
            path = conn.execute("PRAGMA database_list").fetchone()[2]
            self.work = 0
            if path:
                self.pending = _refreshes.submit(_read_committed, path, dim)
            else:
                self.matrix = FloatMatrix.read(conn, dim)
                self.version = newest
                return []
        return dirty

    def _accept_refresh(self, newest):
        if self.pending is None or not self.pending.done():
            return
        if self.pending.exception() is None:
            version, matrix = self.pending.result()
            if version > newest:  # This read transaction still sees an older commit.
                return
            if version > self.version:
                self.matrix, self.version, self.work = matrix, version, 0
        self.pending = None

    def clear(self):
        if self.pending is not None and not self.pending.cancel():
            self.pending.exception()  # Release the worker's SQLite handle before the file can be removed.
        self.pending = self.matrix = None
        self.first_read = True
