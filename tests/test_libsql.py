import json
import sqlite3
import sys

import numpy as np
import pytest

from dowsedb import Index, cli

DIM = 16


def _vec(seed: int) -> list[float]:
    return np.random.RandomState(seed).uniform(-1, 1, DIM).astype(np.float32).tolist()


def _sample_docs() -> list[dict]:
    return [
        {
            "id": f"d{i}",
            "text": f"cats and dogs essay {i}" if i % 2 == 0 else f"cars and planes essay {i}",
            "emb": _vec(i),
        }
        for i in range(10)
    ]


def test_backend_validation_and_missing_libsql(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Unknown backend"):
        Index.open(tmp_path / "bad.db", backend="unknown")

    monkeypatch.setitem(sys.modules, "libsql", None)
    with pytest.raises(ImportError, match=r"dowsedb\[libsql\]"):
        Index.open(tmp_path / "missing.db", backend="libsql")


def test_injected_connection_preserves_caller_ownership():
    raw = sqlite3.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="connection options"):
            Index.open(conn=raw, timeout=1.0)

        with Index.open(conn=raw) as idx:
            idx.index_documents([{"id": "d0", "text": "hello world", "emb": _vec(0)}])
            assert idx.search("hello")[0].id == "d0"

        # Caller still owns the connection after Index.close().
        assert raw.execute("SELECT COUNT(*) FROM documents").fetchone() == (1,)
    finally:
        raw.close()


def test_sync_requires_syncable_connection_and_clears_cache():
    with Index.open(":memory:") as idx:
        with pytest.raises(NotImplementedError):
            idx.sync()

    class _SyncProxy:
        def __init__(self, inner):
            self._inner = inner
            self.synced = 0

        def sync(self):
            self.synced += 1

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    raw = sqlite3.connect(":memory:")
    proxy = _SyncProxy(raw)
    try:
        with Index.open(conn=proxy) as idx:
            idx.index_documents([{"id": "d0", "text": "hello", "emb": _vec(0)}])
            idx.search("", query_embedding=_vec(0), mode="semantic", precision="int16")
            assert "int16" in idx._vectors._entries
            idx.sync()
            assert proxy.synced == 1
            assert idx._vectors._entries == {}
    finally:
        raw.close()


def test_cli_rejects_sync_args_without_libsql_backend(tmp_path):
    with pytest.raises(SystemExit, match="--backend libsql"):
        cli.main(["search", "cats", "--db", str(tmp_path / "x.db"), "--sync-url", "libsql://example.turso.io"])
    with pytest.raises(SystemExit, match="--backend libsql"):
        cli.main(["search", "cats", "--db", str(tmp_path / "x.db"), "--auth-token", "tok"])


def test_libsql_end_to_end_and_sqlite_parity(tmp_path):
    pytest.importorskip("libsql")

    docs = _sample_docs()
    queries = [{"id": "q0", "text": "cats and dogs", "emb": docs[0]["emb"]}]
    store_all = dict(store_int4_embeddings=True, store_int8_embeddings=True, store_full_embeddings=True)

    ref_path = tmp_path / "ref.db"
    lib_path = tmp_path / "lib.db"

    with Index.open(ref_path) as ref, Index.open(lib_path, backend="libsql") as idx:
        for store in (ref, idx):
            store.index_documents(docs, **store_all)
            store.index_queries(queries, **store_all)
            # Re-indexing exercises upsert + FTS/vector delete paths on libsql.
            store.index_documents([docs[0]], **store_all)
            store.update_metadata({"d0": {"reviewed": True}})
            store.optimize_fts()

        assert sorted(idx.documents) == sorted(ref.documents)
        assert sorted(idx.document_embeddings) == sorted(ref.document_embeddings)
        assert idx.documents["d0"]["reviewed"] is True
        assert idx.search("cats dogs", mode="lexical") == ref.search("cats dogs", mode="lexical")
        assert idx.snippet("cats") == ref.snippet("cats")
        assert idx.highlight("planes") == ref.highlight("planes")

        for precision in ("binary", "int4", "int8", "int16", "float"):
            assert idx.batch_search(mode="semantic", precision=precision) == ref.batch_search(
                mode="semantic", precision=precision
            )
        assert idx.batch_search(mode="semantic", precision="binary", rerank=True) == ref.batch_search(
            mode="semantic", precision="binary", rerank=True
        )
        assert idx.batch_search(mode="hybrid", rerank=True) == ref.batch_search(mode="hybrid", rerank=True)

        # Uncommitted transaction streaming path works on libsql cursors.
        idx.conn.execute("BEGIN")
        try:
            hits = idx.search("", query_embedding=docs[0]["emb"], mode="semantic", precision="int16", top_k=3)
            assert hits[0].id == "d0"
        finally:
            idx.conn.rollback()

        # External commit on a second libsql connection invalidates VectorStore via PRAGMA data_version.
        with Index.open(lib_path, backend="libsql") as writer:
            writer.index_documents([{"id": "d_new", "text": "unique zebra", "emb": _vec(99)}])
        hits = idx.search("", query_embedding=_vec(99), mode="semantic", precision="int16", top_k=1)
        assert hits[0].id == "d_new"


def test_libsql_readonly_cross_backend_and_optimize(tmp_path):
    pytest.importorskip("libsql")

    docs = _sample_docs()
    db_path = tmp_path / "lib.db"

    with Index.open(db_path, backend="libsql") as idx:
        idx.index_documents(docs)
        idx.optimize()
        expected = idx.search("cats dogs", query_embedding=docs[0]["emb"], mode="hybrid", rerank=True)

    for backend in ("libsql", "sqlite"):
        with Index.open(db_path, backend=backend, readonly=True) as reader:
            assert reader.search("cats dogs", query_embedding=docs[0]["emb"], mode="hybrid", rerank=True) == expected
            with pytest.raises(sqlite3.OperationalError):
                reader.update_metadata({"d0": {"tag": "x"}})
            with pytest.raises(sqlite3.OperationalError):
                reader.index_documents([docs[0]])
            with pytest.raises(sqlite3.OperationalError):
                reader.index_queries([{"id": "q", "text": "x"}])
            with pytest.raises(sqlite3.OperationalError):
                reader.optimize()
            with pytest.raises(sqlite3.OperationalError):
                reader.optimize_fts()
            with pytest.raises(NotImplementedError):
                reader.sync()


def test_libsql_injected_connection_and_cli(tmp_path, capsys):
    libsql = pytest.importorskip("libsql")

    db_path = tmp_path / "injected.db"
    raw = libsql.connect(str(db_path))
    try:
        with Index.open(conn=raw) as idx:
            idx.index_documents([{"id": "d0", "text": "libsql injected test", "emb": _vec(0)}])
            assert idx.search("injected")[0].id == "d0"
        assert raw.execute("SELECT COUNT(*) FROM documents").fetchone() == (1,)
    finally:
        raw.close()

    docs_jsonl = tmp_path / "docs.jsonl"
    docs_jsonl.write_text(json.dumps({"id": "d1", "text": "turso replica search", "emb": _vec(1)}) + "\n")
    cli_db = tmp_path / "cli_libsql.db"
    assert cli.main(["index", "--db", str(cli_db), "--backend", "libsql", "--documents", str(docs_jsonl)]) == 0
    assert cli.main(["optimize", "--db", str(cli_db), "--backend", "libsql"]) == 0
    assert cli.main(["search", "replica", "--db", str(cli_db), "--backend", "libsql"]) == 0
    results = json.loads(capsys.readouterr().out)
    assert results and results[0]["id"] == "d1"
