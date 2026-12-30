import sqlite3

import numpy as np
import pytest

from dowsedb import Index

DIM = 16


def _vec(seed: int) -> list:
    rng = np.random.RandomState(seed)
    return rng.uniform(-1, 1, DIM).astype(np.float32).tolist()


@pytest.fixture
def index(tmp_path):
    db_path = tmp_path / "idx.db"
    with Index.open(db_path) as idx:
        docs = [
            {
                "id": f"d{i}",
                "text": f"cats and dogs number {i}"
                if i % 2 == 0
                else f"cars and planes number {i}",
                "emb": _vec(i),
            }
            for i in range(12)
        ]
        idx.index_documents(
            docs,
            store_int4_embeddings=True,
            store_int8_embeddings=True,
            store_full_embeddings=True,
        )
        idx.index_queries(
            [{"id": "q0", "text": "cats and dogs", "emb": docs[0]["emb"]}],
            store_int4_embeddings=True,
            store_int8_embeddings=True,
            store_full_embeddings=True,
        )
        yield idx


def test_lexical_search_finds_matching_terms(index):
    results = index.search("cats dogs", mode="lexical", top_k=5)
    assert results
    assert all("cats and dogs" in r.document["text"] for r in results)


def test_highlight_marks_matches_in_the_document_text(index):
    hit = index.highlight("planes")[0]
    assert hit.highlight == hit.document["text"].replace("planes", "<b>planes</b>")


def test_lexical_search_empty_query_returns_nothing(index):
    assert index.search("???", mode="lexical") == []
    assert index.search("cats", mode="lexical", top_k=0) == []


def test_tantivy_no_fts5_tables_unicode_and_sidecar_rebuild(tmp_path):
    import shutil

    db_path = tmp_path / "uni.db"
    body = "Paul’s café — great programming in Lisp! Final Lisp note."
    with Index.open(db_path) as idx:
        idx.index_documents(
            [{"id": "u1", "body": body}, {"id": "u2", "body": "completely unrelated text"}],
            text_field="body",
        )
        # No SQLite FTS5 shadow tables exist.
        fts_tables = idx.conn.execute(
            "SELECT name FROM sqlite_master WHERE name LIKE '%fts%'"
        ).fetchall()
        assert fts_tables == []

        # Exact UTF-8 highlight and custom-tag snippet work with custom text_field.
        hl = idx.highlight("lisp", pre="<mark>", post="</mark>")[0]
        assert hl.id == "u1"
        assert hl.highlight == body.replace("Lisp", "<mark>Lisp</mark>")

        snip = idx.snippet("lisp", pre="[", post="]", ellipsis="~", max_tokens=5)[0]
        assert snip.id == "u1"
        assert "[Lisp]" in snip.snippet

        # raw=True supports Tantivy/Lucene phrase syntax.
        assert [r.id for r in idx.search('"programming in lisp"', mode="lexical", raw=True)] == [
            "u1"
        ]

    # Deleting the sidecar simulates opening a freshly synced Turso replica or copied .db file.
    shutil.rmtree(tmp_path / "uni.db.dowse")
    with Index.open(db_path) as idx:
        hits = idx.search("program lisp", mode="lexical")
        assert [h.id for h in hits] == ["u1"]


def test_deferred_flush_batch_warm_writer_wal_and_threads(tmp_path):
    db_path = tmp_path / "write_opts.db"
    with Index.open(db_path, wal=True, lexical_threads=2) as idx:
        assert idx.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert idx.conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL

        # Default deferred flushing buffers 1-by-1 upserts and deduplicates before lexical read.
        idx.index_documents([{"id": "d0", "text": "first draft alpha", "emb": _vec(0)}])
        idx.index_documents([{"id": "d0", "text": "second draft beta", "emb": _vec(0)}])
        idx.index_documents([{"id": "d1", "text": "third draft gamma", "emb": _vec(1)}])
        assert idx.search("alpha", mode="lexical") == []
        assert [h.id for h in idx.search("beta", mode="lexical")] == ["d0"]
        assert [h.id for h in idx.search("gamma", mode="lexical")] == ["d1"]

        # Index.batch() groups multiple writes atomically (rollback discards both SQLite and Tantivy).
        with pytest.raises(sqlite3.DatabaseError), idx.batch():  # noqa: PT012
            idx.index_documents([{"id": "d_ok", "text": "rolled back token", "emb": _vec(2)}])
            idx.index_documents([{"id": "d_bad", "text": "bad dim", "emb": _vec(3) * 2}])
        assert "d_ok" not in idx.documents
        assert idx.search("rolled", mode="lexical") == []

        with idx.batch():
            idx.index_documents([{"id": "d2", "text": "batched delta", "emb": _vec(2)}])
            idx.index_documents([{"id": "d3", "text": "batched epsilon", "emb": _vec(3)}])
        assert {h.id for h in idx.search("batched", mode="lexical")} == {"d2", "d3"}

        # warm_writer() keeps a reusable Tantivy writer across interleaved write + lexical reads.
        with idx.warm_writer():
            idx.index_documents([{"id": "d4", "text": "interleaved zeta", "emb": _vec(4)}])
            assert [h.id for h in idx.search("zeta", mode="lexical")] == ["d4"]
            idx.index_documents([{"id": "d5", "text": "interleaved eta", "emb": _vec(5)}])
            assert [h.id for h in idx.search("eta", mode="lexical")] == ["d5"]
        assert idx._lexical._writer is None

        # Multi-batch bulk_session absorbs pending docs, updates duplicate IDs across batches,
        # and self-heals cleanly if a later batch fails.
        idx.index_documents([{"id": "d6", "text": "pending theta", "emb": _vec(6)}])
        bulk_docs = [{"id": f"b{i}", "text": f"bulkdoc {i}", "emb": _vec(i)} for i in range(12)]
        bulk_docs.append({"id": "b0", "text": "bulkdoc updated omega", "emb": _vec(0)})
        idx.index_documents(bulk_docs, batch_size=5)
        assert [h.id for h in idx.search("theta", mode="lexical")] == ["d6"]
        assert [h.id for h in idx.search("omega", mode="lexical")] == ["b0"]

        # Multi-batch failure after batch 1 commits to SQLite leaves Tantivy self-healing on next read.
        bad_stream = [
            {"id": "ok1", "text": "survived kappa", "emb": _vec(1)},
            {"id": "ok2", "text": "survived lambda", "emb": _vec(2)},
            {"id": "bad3", "text": "bad", "emb": [1.0, 2.0]},
        ]
        with pytest.raises(sqlite3.DatabaseError):
            idx.index_documents(bad_stream, batch_size=2)
        assert [h.id for h in idx.search("kappa", mode="lexical")] == ["ok1"]

        # Large Index.batch() (>= 256 docs) commits in one bulk Tantivy session.
        with idx.batch():
            idx.index_documents(
                [
                    {"id": f"lb{i}", "text": f"largebatch token{i}", "emb": _vec(i)}
                    for i in range(260)
                ],
                batch_size=100,
            )
        assert [h.id for h in idx.search("token259", mode="lexical")] == ["lb259"]

    with pytest.raises(ValueError, match="lexical_threads"):
        Index.open(db_path, lexical_threads=0)


@pytest.mark.parametrize("precision", ["binary", "int4", "int8", "int16", "float"])
def test_semantic_search_ranks_query_id_first(index, precision):
    run = index.batch_search(mode="semantic", precision=precision)
    results = run["q0"]
    assert results[0].id == "d0"


def test_semantic_rerank_of_itself_raises(index):
    with pytest.raises(ValueError, match="no-op"):
        index.batch_search(mode="semantic", precision="binary", rerank="binary")


def test_binary_rerank_adds_cosine_similarity(index):
    for rerank in (True, "int16", "float"):
        run = index.batch_search(mode="semantic", precision="binary", rerank=rerank)
        top = run["q0"][0]
        assert top.id == "d0"
        assert "hamming_distance" in top
        assert "cosine_similarity" in top
        assert top.cosine_similarity == pytest.approx(1.0, abs=1e-4)


def test_rerank_depth_can_change_the_top_hit():
    with Index.open(":memory:") as idx:
        idx.index_documents(
            [
                {"id": "sign-match", "text": "one", "emb": [1, 8, 1, 1, 1, 1, 1, 1]},
                {"id": "cosine-match", "text": "two", "emb": [8, -1, 1, 1, 1, 1, 1, 1]},
            ]
        )
        idx.index_queries([{"id": "q", "emb": [8, 1, 1, 1, 1, 1, 1, 1]}])
        options = {"mode": "semantic", "top_k": 1, "rerank": True}
        assert idx.batch_search("q", rerank_depth=1, **options)["q"][0].id == "sign-match"
        assert idx.batch_search("q", rerank_depth=2, **options)["q"][0].id == "cosine-match"


def test_hybrid_search_combines_lexical_and_semantic(index):
    run = index.batch_search(mode="hybrid", rerank=True)
    results = run["q0"]
    assert results
    assert all("rrf_score" in r for r in results)


def test_reindexing_a_document_does_not_duplicate_its_embedding(index):
    before = len(index.document_embeddings)
    index.index_documents([{"id": "d0", "text": "cats and dogs number 0 updated", "emb": _vec(0)}])
    assert len(index.document_embeddings) == before


def test_failed_replacement_preserves_the_indexed_document(index):
    original = index.documents["d0"]
    with pytest.raises(sqlite3.DatabaseError):
        index.index_documents([{"id": "d0", "text": "replacement", "emb": _vec(0) * 2}])

    assert index.documents["d0"] == original
    assert index.search("replacement") == []


def test_embedding_properties_round_trip(index):
    assert index.document_embeddings["d0"].dtype == np.int16
    assert index.document_embeddings["d0"].shape == (DIM,)
    assert index.document_embeddings_int16["d0"].dtype == np.int16
    assert index.document_embeddings_float["d0"].dtype == np.float32
    assert index.document_embeddings_float["d0"].shape == (DIM,)
    assert index.document_embeddings_binary["d0"].dtype == np.uint8
    assert index.document_embeddings_int8["d0"].dtype == np.int8
    assert index.document_embeddings_int8["d0"].shape == (DIM,)
    assert index.document_embeddings_int4["d0"].dtype == np.uint8
    assert index.document_embeddings_int4["d0"].shape == ((DIM + 1) // 2,)

    with pytest.raises(KeyError):
        index.document_embeddings["does-not-exist"]


def test_default_embedding_storage_is_binary_and_int16(tmp_path):
    with Index.open(tmp_path / "idx.db") as idx:
        idx.index_documents([{"id": "1", "text": "hello", "emb": _vec(0)}])
        assert len(idx.document_embeddings) == 1
        assert idx.document_embeddings["1"].dtype == np.int16
        assert len(idx.document_embeddings_binary) == 1
        assert len(idx.document_embeddings_float) == 0
        assert len(idx.document_embeddings_int8) == 0
        assert len(idx.document_embeddings_int4) == 0
        with pytest.raises(KeyError):
            idx.document_embeddings_float["1"]
        with pytest.raises(KeyError):
            idx.document_embeddings_int8["1"]
        with pytest.raises(KeyError):
            idx.document_embeddings_int4["1"]


def test_semantic_search_without_model_or_embedding_raises(tmp_path):
    with Index.open(tmp_path / "idx.db") as idx:
        idx.index_documents([{"id": "1", "text": "hello", "emb": _vec(0)}])
        with pytest.raises(RuntimeError):
            idx.search("some ad-hoc text", mode="semantic")


def test_write_trec_and_to_dataframe(index, tmp_path):
    run = index.batch_search(mode="lexical")
    out = tmp_path / "run.trec"
    run.write_trec(out, tag="test")
    lines = out.read_text().strip().splitlines()
    assert lines
    for line in lines:
        _qid, q0, _docid, _rank, _score, tag = line.split()
        assert q0 == "Q0"
        assert tag == "test"

    pd = pytest.importorskip("pandas")
    df = run.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert {"query_id", "rank", "id"}.issubset(df.columns)


def test_unified_sidecar_delta_overlay_readonly_cache_dir_and_optimize(tmp_path):
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    from dowsedb.storage.vector_store import DeltaMatrix

    db_path = tmp_path / "refs.db"
    custom_cache = tmp_path / "local_cache"
    store_all = {
        "store_int4_embeddings": True,
        "store_int8_embeddings": True,
        "store_full_embeddings": True,
    }
    base_docs = [
        {"id": f"d{i:02d}", "text": f"paper alpha topic {i}", "emb": _vec(i)} for i in range(12)
    ]
    queries = [{"id": "q0", "text": "paper alpha", "emb": base_docs[0]["emb"]}]

    # 1. Unified cache_dir keeps both tantivy/ and vectors/ outside the DB folder.
    with Index.open(db_path, wal=True, cache_dir=custom_cache) as idx:
        idx.index_documents(base_docs, **store_all)
        idx.index_queries(queries, **store_all)
        assert not (tmp_path / "refs.db.dowse").exists()
        assert idx.search("alpha", mode="lexical")
        assert (
            idx.search("", query_embedding=base_docs[0]["emb"], mode="semantic", precision="int16")[
                0
            ].id
            == "d00"
        )
        assert (custom_cache / "tantivy" / "meta.json").is_file()
        assert list((custom_cache / "vectors").glob("int16-v*"))
        idx.optimize()
        base_int16_dirs = list((custom_cache / "vectors").glob("int16-v*"))
        assert len(base_int16_dirs) == 1

        # Metadata-only edits do not bump vector_version or rebuild vector sidecars.
        vec_ver_before = idx.conn.execute(
            "SELECT value FROM dowse_meta WHERE key='vector_version'"
        ).fetchone()[0]
        idx.update_metadata({"d00": {"reviewed": True, "limit": float("inf")}})
        assert (
            idx.conn.execute("SELECT value FROM dowse_meta WHERE key='vector_version'").fetchone()[
                0
            ]
            == vec_ver_before
        )
        assert idx.documents["d00"]["limit"] == float("inf")
        with pytest.raises(ValueError, match="ID and text fields"):
            idx.update_metadata({"d00": {"tag": "x"}}, id_field="docid")

        # 2. Live incremental upserts (new doc, overwritten top hit, exact tie, removed embedding)
        #    use DeltaMatrix on top of the immutable memmapped base without rebuilding on disk.
        exact_q = [1.0, 0.0001] + [0.0] * (DIM - 2)
        idx.index_documents(
            [
                {"id": "d_new", "text": "brand new discovery", "emb": exact_q},
                {"id": "a_tie", "text": "tie with base", "emb": base_docs[0]["emb"]},
                {"id": "d00", "text": "overwritten d00", "emb": [-x for x in base_docs[0]["emb"]]},
                {"id": "d01", "text": "d01 without embedding"},
            ],
            **store_all,
        )
        # Base generation directory on disk was NOT rewritten.
        assert list((custom_cache / "vectors").glob("int16-v*")) == base_int16_dirs

        # Build an in-memory reference index with identical final state to assert bit-for-bit parity.
        with Index.open(":memory:") as ref:
            ref.index_documents(base_docs, **store_all)
            ref.flush()
            ref.index_queries(queries, **store_all)
            ref.update_metadata({"d00": {"reviewed": True, "limit": float("inf")}})
            ref.index_documents(
                [
                    {"id": "d_new", "text": "brand new discovery", "emb": exact_q},
                    {"id": "a_tie", "text": "tie with base", "emb": base_docs[0]["emb"]},
                    {
                        "id": "d00",
                        "text": "overwritten d00",
                        "emb": [-x for x in base_docs[0]["emb"]],
                    },
                    {"id": "d01", "text": "d01 without embedding"},
                ],
                **store_all,
            )
            for precision in ("binary", "int4", "int8", "int16", "float"):
                assert (
                    idx.batch_search("q0", mode="semantic", precision=precision)["q0"]
                    == ref.batch_search("q0", mode="semantic", precision=precision)["q0"]
                )
                assert idx.search(
                    "", query_embedding=exact_q, mode="semantic", precision=precision, top_k=5
                ) == ref.search(
                    "", query_embedding=exact_q, mode="semantic", precision=precision, top_k=5
                )
            assert isinstance(idx._vectors._entries["int16"].matrix, DeltaMatrix)
            idx_hybrid = idx.batch_search("q0", mode="hybrid", rerank="int16")
            ref_hybrid = ref.batch_search("q0", mode="hybrid", rerank="int16")
            assert [
                (r.id, r.rrf_score, r.lexical_rank, r.semantic_rank, r.cosine_similarity)
                for r in idx_hybrid["q0"]
            ] == [
                (r.id, r.rrf_score, r.lexical_rank, r.semantic_rank, r.cosine_similarity)
                for r in ref_hybrid["q0"]
            ]
            assert (
                idx.search("discovery", query_embedding=exact_q, mode="lexical", rerank="int16")[
                    0
                ].id
                == "d_new"
            )
            expected_after_edits = idx_hybrid

        # 3. Concurrent readonly=True reader sees live WAL commits and rejects all writes.
        idx.flush()
        with Index.open(db_path, readonly=True, cache_dir=custom_cache) as reader:
            assert reader.batch_search("q0", mode="hybrid", rerank="int16") == expected_after_edits
            assert [r.id for r in reader.search("discovery")] == ["d_new"]
            for fn in (
                lambda: reader.index_documents([{"id": "x", "text": "x"}]),
                lambda: reader.index_queries([{"id": "x", "text": "x"}]),
                lambda: reader.update_metadata({"d00": {"reviewed": False}}),
                lambda: reader.batch(),
                lambda: reader.warm_writer(),
                lambda: reader.flush(),
                lambda: reader.optimize(),
                lambda: reader.optimize_fts(),
            ):
                with pytest.raises(sqlite3.OperationalError):
                    fn()
            with pytest.raises(NotImplementedError):
                reader.sync()

            # Concurrent live upsert + optimize while a readonly reader searches on another thread.
            def _writer_loop():
                with Index.open(db_path, wal=True, cache_dir=custom_cache) as writer:
                    for step in range(8):
                        writer.index_documents(
                            [
                                {
                                    "id": f"live_{step}",
                                    "text": f"concurrent paper {step}",
                                    "emb": _vec(100 + step),
                                }
                            ],
                            **store_all,
                        )
                    writer.optimize()

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(_writer_loop)
                for _ in range(12):
                    hits = reader.search(
                        "paper", query_embedding=exact_q, mode="hybrid", rerank="int16"
                    )
                    assert hits
                fut.result()

            assert reader.search("concurrent paper 7")[0].id == "live_7"
            assert (
                reader.search(
                    "", query_embedding=_vec(107), mode="semantic", precision="int16", top_k=1
                )[0].id
                == "live_7"
            )

        # 4. optimize() compacts to the latest generation; once idx releases its older mmap,
        #    obsolete generations are pruned cleanly (including on Windows).
        idx.optimize()
        assert len(list((custom_cache / "vectors").glob("int16-v*"))) == 1

        # Auto-compaction triggers once delta edits exceed the overlay threshold.
        before_auto = list((custom_cache / "vectors").glob("int16-v*"))
        idx.index_documents(
            [
                {"id": f"auto_{i}", "text": f"auto doc {i}", "emb": _vec(200 + i)}
                for i in range(520)
            ],
            batch_size=100,
        )
        assert (
            idx.search("", query_embedding=_vec(719), mode="semantic", precision="int16", top_k=1)[
                0
            ].id
            == "auto_519"
        )
        after_auto = list((custom_cache / "vectors").glob("int16-v*"))
        assert len(after_auto) == 1
        assert after_auto != before_auto
        assert not isinstance(idx._vectors._entries["int16"].matrix, DeltaMatrix)

    # 5. Deleting the entire sidecar (simulating single-file DB sync) works for both readonly and writable opens.
    shutil.rmtree(custom_cache)
    with Index.open(db_path, readonly=True, cache_dir=custom_cache) as reader:
        assert [r.id for r in reader.search("discovery")] == ["d_new"]
        assert (
            reader.search(
                "", query_embedding=_vec(107), mode="semantic", precision="int16", top_k=1
            )[0].id
            == "live_7"
        )
        assert not custom_cache.exists()  # readonly never writes files to disk

    with Index.open(db_path, cache_dir=custom_cache) as idx:
        assert [r.id for r in idx.search("discovery")] == ["d_new"]
        assert (
            idx.search("", query_embedding=_vec(107), mode="semantic", precision="int16", top_k=1)[
                0
            ].id
            == "live_7"
        )
        assert (custom_cache / "tantivy" / "meta.json").is_file()
        assert list((custom_cache / "vectors").glob("int16-v*"))

    # 6. Replacing the .db file without deleting its sidecar auto-heals via index_id mismatch.
    for suffix in ("", "-wal", "-shm"):
        candidate = tmp_path / f"refs.db{suffix}"
        if candidate.exists():
            candidate.unlink()
    with Index.open(db_path, cache_dir=custom_cache) as fresh:
        fresh.index_documents(
            [{"id": "brand_new", "text": "completely fresh library", "emb": _vec(77)}]
        )
        assert [r.id for r in fresh.search("discovery")] == []
        assert [r.id for r in fresh.search("completely fresh")] == ["brand_new"]
        assert (
            fresh.search("", query_embedding=_vec(77), mode="semantic", precision="int16", top_k=1)[
                0
            ].id
            == "brand_new"
        )

    # Validation checks for readonly and cache_dir options.
    with pytest.raises(ValueError, match="cache_dir"):
        Index.open(":memory:", cache_dir=custom_cache)
    with pytest.raises(ValueError, match="readonly"):
        Index.open(":memory:", readonly=True)
    with pytest.raises(ValueError, match="readonly"):
        Index.open(db_path, readonly=True, wal=True)


def test_rerank_trec_scores_and_query_edge_cases(tmp_path):
    with Index.open(tmp_path / "edge.db") as idx:
        idx.index_documents(
            [
                {"id": "z", "text": "42 alpha", "emb": [8, -1, 1, 1, 1, 1, 1, 1]},
                {"id": "a", "text": "42 tie", "emb": [8, -1, 1, 1, 1, 1, 1, 1]},
                {"id": "d2", "text": "42 beta", "emb": [1, 8, 1, 1, 1, 1, 1, 1]},
                {"id": "dzero", "text": "42 zero", "emb": [0] * 8},
            ],
            store_int4_embeddings=True,
            store_int8_embeddings=True,
        )
        # Store only default (binary + int16) query vectors to verify derivation for int8/int4.
        idx.index_queries([{"id": "q", "text": 42, "emb": [8, 1, 1, 1, 1, 1, 1, 1]}])

        # Tie-breaking by external ID is consistent across full search and reranking.
        assert idx.batch_search("q", mode="semantic", precision="int16", top_k=1)["q"][0].id == "a"
        assert idx.batch_search("q", mode="semantic", precision="int8", top_k=1)["q"][0].id == "a"
        assert idx.batch_search("q", mode="semantic", precision="int4", top_k=1)["q"][0].id == "a"
        reranked = idx.batch_search("q", mode="lexical", rerank=True, top_k=3)["q"]
        assert [r.id for r in reranked] == ["a", "z", "d2"]

        # Descending-precision rerank writes the rerank score (non-increasing) in TREC output.
        run = idx.batch_search("q", mode="semantic", precision="int16", rerank="binary", top_k=2)
        out = tmp_path / "rerank.trec"
        run.write_trec(out)
        trec_scores = [float(line.split()[4]) for line in out.read_text().strip().splitlines()]
        assert trec_scores[0] >= trec_scores[1]

    # Non-multiple-of-8 binary and odd-dimension int4 indexes enforce their true dimension.
    with Index.open(tmp_path / "dim11.db") as idx:
        idx.index_documents(
            [
                {"id": "d1", "text": "a", "emb": [5.0, 1.0] + [0.1] * 9},
                {"id": "d2", "text": "b", "emb": [-5.0, 1.0] + [0.1] * 9},
            ],
            store_int16_embeddings=False,
            store_int4_embeddings=True,
        )
        assert idx.document_embeddings_int4["d1"].shape == (6,)
        (hit,) = idx.search(
            "", query_embedding=[5.0, 1.0] + [0.1] * 9, mode="semantic", precision="int4", top_k=1
        )
        assert hit.id == "d1"
        assert "int4_similarity" in hit
        with pytest.raises(sqlite3.DatabaseError):
            idx.index_documents(
                [{"id": "d3", "text": "c", "emb": [1.0] * 12}], store_int16_embeddings=False
            )
        with pytest.raises(sqlite3.DatabaseError):
            idx.search("", query_embedding=[1.0] * 12, mode="semantic", precision="binary")
        with pytest.raises(sqlite3.DatabaseError):
            idx.search("", query_embedding=[1.0] * 12, mode="semantic", precision="int4")


def test_large_index_ivf_delta_overlay_and_nprobe(tmp_path):
    from dowsedb.storage.vector_store import DeltaMatrix

    rng = np.random.default_rng(0)
    n_docs = 4200
    vecs = rng.standard_normal((n_docs, DIM)).astype(np.float32)
    # Scatter exact ties across document IDs to verify deterministic ascending-ID tie-breaking.
    for i in range(50, n_docs, 200):
        vecs[i] = vecs[50]
    docs = [{"id": f"d{i:04d}", "text": f"doc {i}", "emb": vecs[i]} for i in range(n_docs)]
    queries = [
        {"id": "q0", "text": "q0", "emb": vecs[50]},
        {"id": "q1", "text": "q1", "emb": -vecs[50]},
        {"id": "q2", "text": "q2", "emb": rng.standard_normal(DIM).astype(np.float32)},
        {"id": "q3", "text": "q3", "emb": rng.standard_normal(DIM).astype(np.float32)},
    ]

    db_path = tmp_path / "large.db"
    with Index.open(":memory:") as ref:
        ref.index_documents(docs, batch_size=1000)
        ref.index_queries(queries)
        expected = ref.batch_search(
            mode="semantic", precision="int16", top_k=10, include_documents=False
        )

    with Index.open(db_path) as idx:
        idx.index_documents(docs, batch_size=1000)
        idx.index_queries(queries)

        # File-backed Index automatically builds memmapped IVF sidecar and matches exact scan bit-for-bit.
        exact_batch = idx.batch_search(
            mode="semantic", precision="int16", top_k=10, include_documents=False
        )
        assert exact_batch == expected
        ivf_dirs = list((tmp_path / "large.db.dowse" / "vectors").glob("int16-v*"))
        assert len(ivf_dirs) == 1
        assert (ivf_dirs[0] / "int16-centroids.npy").is_file()

        for q in queries:
            exact_one = idx.search(
                "", query_embedding=q["emb"], mode="semantic", precision="int16", top_k=10
            )
            assert [(h.id, h.cosine_similarity) for h in exact_one] == [
                (h.id, h.cosine_similarity) for h in expected[q["id"]]
            ]
        # nprobe >= cluster count matches exact search.
        full_probe = idx.batch_search(
            mode="semantic", precision="int16", top_k=10, include_documents=False, nprobe=10_000
        )
        assert full_probe == expected
        # Approximate nprobe returns sorted hits and agrees between single and batch search.
        approx_batch = idx.batch_search(
            mode="semantic", precision="int16", top_k=10, include_documents=False, nprobe=4
        )
        for q in queries:
            approx_one = idx.search(
                "", query_embedding=q["emb"], mode="semantic", precision="int16", top_k=10, nprobe=4
            )
            assert approx_one
            assert [(h.id, h.cosine_similarity) for h in approx_one] == [
                (h.id, h.cosine_similarity) for h in approx_batch[q["id"]]
            ]
        for bad in (0, -1, True):
            with pytest.raises(ValueError, match="nprobe"):
                idx.search(
                    "",
                    query_embedding=queries[0]["emb"],
                    mode="semantic",
                    precision="int16",
                    nprobe=bad,
                )
            with pytest.raises(ValueError, match="nprobe"):
                idx.batch_search(mode="semantic", precision="int16", nprobe=bad)

        # Incremental edits on top of the IVF base stay in DeltaMatrix without rebuilding IVF.
        delta_edits = [
            {"id": "d0000_tie", "text": "delta tie", "emb": vecs[50]},
            {"id": "d0050", "text": "overwritten tie leader", "emb": -vecs[50]},
            {"id": "d0250", "text": "removed embedding"},
            {"id": "z_new", "text": "new exact match", "emb": queries[2]["emb"]},
        ]
        idx.index_documents(delta_edits)
        assert list((tmp_path / "large.db.dowse" / "vectors").glob("int16-v*")) == ivf_dirs
        delta_batch = idx.batch_search(
            mode="semantic", precision="int16", top_k=10, include_documents=False
        )
        assert isinstance(idx._vectors._entries["int16"].matrix, DeltaMatrix)
        assert delta_batch["q0"][0].id == "d0000_tie"
        assert "d0050" not in [h.id for h in delta_batch["q0"]]
        assert "d0250" not in [h.id for h in delta_batch["q0"]]
        assert delta_batch["q2"][0].id == "z_new"
        # Approximate nprobe also immediately finds newly added delta hits.
        assert (
            idx.search(
                "",
                query_embedding=queries[2]["emb"],
                mode="semantic",
                precision="int16",
                top_k=3,
                nprobe=4,
            )[0].id
            == "z_new"
        )

        # optimize() compacts IVF to the new version, prunes the old dir, and matches delta results bit-for-bit.
        idx.optimize()
        new_ivf_dirs = list((tmp_path / "large.db.dowse" / "vectors").glob("int16-v*"))
        assert len(new_ivf_dirs) == 1
        assert new_ivf_dirs != ivf_dirs
        assert (new_ivf_dirs[0] / "int16-centroids.npy").is_file()
        compacted_batch = idx.batch_search(
            mode="semantic", precision="int16", top_k=10, include_documents=False
        )
        assert compacted_batch == delta_batch


def test_batch_atomicity_nested_savepoints_and_external_transactions(tmp_path):
    db_path = tmp_path / "atomic.db"
    with Index.open(db_path, wal=True) as idx:
        idx.index_documents([{"id": "x", "text": "baseline alpha", "emb": _vec(0)}])
        idx.flush()
        lex_ver_before = int(
            idx.conn.execute("SELECT value FROM dowse_meta WHERE key='lexical_version'").fetchone()[
                0
            ]
        )
        vec_ver_before = int(
            idx.conn.execute("SELECT value FROM dowse_meta WHERE key='vector_version'").fetchone()[
                0
            ]
        )

        # Repro: update_metadata() before index_documents() rolls back atomically on batch error.
        with pytest.raises(RuntimeError, match="abort batch"), idx.batch():  # noqa: PT012
            idx.update_metadata({"x": {"reviewed": True}})
            idx.index_documents([{"id": "y", "text": "uncommitted beta", "emb": _vec(1)}])
            raise RuntimeError("abort batch")

        assert "reviewed" not in idx.documents["x"]
        assert "y" not in idx.documents
        assert idx.search("beta", mode="lexical") == []
        assert (
            int(
                idx.conn.execute(
                    "SELECT value FROM dowse_meta WHERE key='lexical_version'"
                ).fetchone()[0]
            )
            == lex_ver_before
        )
        assert (
            int(
                idx.conn.execute(
                    "SELECT value FROM dowse_meta WHERE key='vector_version'"
                ).fetchone()[0]
            )
            == vec_ver_before
        )

        # Nested batch() and multi-chunk index_documents() roll back cleanly on caught inner errors.
        with idx.batch():
            idx.index_documents([{"id": "keep1", "text": "outer keep one", "emb": _vec(2)}])
            with pytest.raises(RuntimeError, match="abort inner"), idx.batch():  # noqa: PT012
                idx.update_metadata({"x": {"reviewed": True}})
                idx.index_documents([{"id": "discard1", "text": "inner discard", "emb": _vec(3)}])
                raise RuntimeError("abort inner")
            with pytest.raises(sqlite3.DatabaseError):
                idx.index_documents(
                    [
                        {"id": "chunk_ok", "text": "chunk one should rollback", "emb": _vec(4)},
                        {"id": "chunk_bad", "text": "bad dim", "emb": [1.0, 2.0]},
                    ],
                    batch_size=1,
                )
            idx.index_documents([{"id": "keep2", "text": "outer keep two", "emb": _vec(5)}])

        assert "reviewed" not in idx.documents["x"]
        assert "discard1" not in idx.documents
        assert "chunk_ok" not in idx.documents
        assert {r.id for r in idx.search("keep", mode="lexical")} == {"keep1", "keep2"}
        assert idx.search("discard", mode="lexical") == []
        assert idx.search("chunk", mode="lexical") == []
        assert (
            idx.search("", query_embedding=_vec(5), mode="semantic", precision="int16", top_k=1)[
                0
            ].id
            == "keep2"
        )

    # Caller-owned BEGIN and isolation_level=None connections are respected without premature commits.
    for isolation_kw in ({}, {"isolation_level": None}):
        ext_path = tmp_path / f"ext_{bool(isolation_kw)}.db"
        raw = sqlite3.connect(ext_path, **isolation_kw)
        try:
            with Index.open(ext_path, conn=raw) as idx:
                idx.index_documents([{"id": "d0", "text": "seed doc", "emb": _vec(0)}])
                idx.flush()
                disk_ver_before = (
                    (ext_path.parent / f"{ext_path.name}.dowse" / "tantivy" / ".dowse_version")
                    .read_text()
                    .strip()
                )

                raw.execute("BEGIN")
                idx.update_metadata({"d0": {"tag": "staged"}})
                idx.index_documents([{"id": "d_ext", "text": "external tx doc", "emb": _vec(6)}])
                with idx.batch():
                    idx.index_documents(
                        [{"id": "d_ext_batch", "text": "external batch doc", "emb": _vec(7)}]
                    )
                assert raw.in_transaction
                assert (
                    ext_path.parent / f"{ext_path.name}.dowse" / "tantivy" / ".dowse_version"
                ).read_text().strip() == disk_ver_before
                assert [r.id for r in idx.search("external batch", mode="lexical")] == [
                    "d_ext_batch",
                    "d_ext",
                ]
                raw.rollback()

                assert "tag" not in idx.documents["d0"]
                assert "d_ext" not in idx.documents
                assert "d_ext_batch" not in idx.documents
                assert idx.search("external", mode="lexical") == []

                raw.execute("BEGIN")
                idx.index_documents(
                    [{"id": "d_committed", "text": "external committed doc", "emb": _vec(8)}]
                )
                assert raw.in_transaction
                raw.commit()

                assert [r.id for r in idx.search("external committed", mode="lexical")] == [
                    "d_committed"
                ]
                assert (
                    idx.search(
                        "", query_embedding=_vec(8), mode="semantic", precision="int16", top_k=1
                    )[0].id
                    == "d_committed"
                )
        finally:
            raw.close()


def test_uncommitted_reads_and_post_commit_sidecar_publishing(tmp_path):
    db_path = tmp_path / "uncommitted.db"
    sidecar = tmp_path / "uncommitted.db.dowse"
    with Index.open(db_path, wal=True) as idx:
        idx.index_documents([{"id": "d0", "text": "initial baseline", "emb": _vec(0)}])
        idx.index_queries([{"id": "q_ghost", "text": "ghost uncommitted", "emb": _vec(9)}])
        assert [r.id for r in idx.search("baseline", mode="lexical")] == ["d0"]
        assert (
            idx.search("", query_embedding=_vec(0), mode="semantic", precision="int16", top_k=1)[
                0
            ].id
            == "d0"
        )

        tantivy_ver_before = (sidecar / "tantivy" / ".dowse_version").read_text().strip()
        vec_dirs_before = sorted(p.name for p in (sidecar / "vectors").iterdir())

        with (  # noqa: PT012
            Index.open(db_path, readonly=True) as reader,
            pytest.raises(RuntimeError, match="rollback ghost"),
            idx.batch(),
        ):
            idx.update_metadata({"d0": {"reviewed": True}})
            idx.index_documents(
                [{"id": "d_ghost", "text": "ghost uncommitted secret", "emb": _vec(9)}]
            )

            # Reads inside the transaction see uncommitted metadata, text, and vectors.
            assert idx.documents["d0"]["reviewed"] is True
            assert [r.id for r in idx.search("ghost", mode="lexical")] == ["d_ghost"]
            assert [r.id for r in idx.snippet("ghost")] == ["d_ghost"]
            assert [r.id for r in idx.highlight("ghost")] == ["d_ghost"]
            assert (
                idx.search(
                    "", query_embedding=_vec(9), mode="semantic", precision="int16", top_k=1
                )[0].id
                == "d_ghost"
            )
            assert (
                idx.search("ghost", query_embedding=_vec(9), mode="hybrid", rerank=True, top_k=1)[
                    0
                ].id
                == "d_ghost"
            )
            assert idx.batch_search("q_ghost", mode="lexical")["q_ghost"][0].id == "d_ghost"
            assert (
                idx.batch_search("q_ghost", mode="semantic", precision="int16")["q_ghost"][0].id
                == "d_ghost"
            )

            # Sidecars on disk and concurrent readonly readers remain untouched until commit.
            assert (
                sidecar / "tantivy" / ".dowse_version"
            ).read_text().strip() == tantivy_ver_before
            assert sorted(p.name for p in (sidecar / "vectors").iterdir()) == vec_dirs_before
            assert reader.search("ghost", mode="lexical") == []
            assert (
                reader.search(
                    "", query_embedding=_vec(9), mode="semantic", precision="int16", top_k=1
                )[0].id
                == "d0"
            )

            # Maintenance operations that publish sidecars are rejected inside active transactions.
            for fn in (idx.flush, idx.optimize, idx.optimize_fts):
                with pytest.raises(sqlite3.OperationalError, match="active transaction"):
                    fn()

            raise RuntimeError("rollback ghost")

        # Subsequent real commit reusing the same version numbers must not collide with rolled-back state.
        idx.index_documents([{"id": "d_real", "text": "real committed document", "emb": _vec(10)}])
        assert "reviewed" not in idx.documents["d0"]
        assert "d_ghost" not in idx.documents
        assert idx.search("ghost", mode="lexical") == []
        assert [r.id for r in idx.search("real committed", mode="lexical")] == ["d_real"]
        assert (
            idx.search("", query_embedding=_vec(10), mode="semantic", precision="int16", top_k=1)[
                0
            ].id
            == "d_real"
        )


def test_catastrophic_sidecar_transaction_and_search_guards(tmp_path):
    import unicodedata

    # 1. Version gap between buffered writes must not drop committed docs from Tantivy, and flush() must publish.
    gap_db = tmp_path / "gap.db"
    with Index.open(gap_db) as idx:
        idx.index_documents([{"id": "d1", "text": "alpha"}])
        idx.conn.execute("BEGIN")
        idx.index_documents([{"id": "d2", "text": "beta"}])
        idx.conn.commit()
        idx.index_documents([{"id": "d3", "text": "gamma"}])
        idx.flush()
        assert [r.id for r in idx.search("beta", mode="lexical")] == ["d2"]
    with Index.open(gap_db) as reopened:
        assert [r.id for r in reopened.search("beta", mode="lexical")] == ["d2"]

    # 2. Two writable handles with buffered writes must flush and close without RecursionError.
    dual_db = tmp_path / "dual.db"
    with Index.open(dual_db, wal=True) as idx1, Index.open(dual_db, wal=True) as idx2:
        idx1.index_documents([{"id": "w1", "text": "writer one"}])
        idx2.index_documents([{"id": "w2", "text": "writer two"}])
        idx1.flush()
        assert {r.id for r in idx2.search("writer", mode="lexical")} == {"w1", "w2"}

    # 3. Index.open(conn=raw) must not prematurely commit a caller's active transaction.
    raw = sqlite3.connect(":memory:")
    try:
        raw.execute("CREATE TABLE caller_t(x)")
        raw.commit()
        raw.execute("BEGIN")
        raw.execute("INSERT INTO caller_t VALUES (1)")
        with Index.open(conn=raw):
            assert raw.in_transaction
        raw.rollback()
        assert raw.execute("SELECT COUNT(*) FROM caller_t").fetchone() == (0,)
    finally:
        raw.close()

    # 4. update_metadata() must not mutate stored text_field or configured lang_field; text=None must not index "None".
    with Index.open(tmp_path / "meta.db", languages=("en", "de")) as idx:
        idx.index_documents(
            [{"id": "d1", "body": "original", "text": "dummy", "lang": "en"}], text_field="body"
        )
        with pytest.raises(ValueError, match="non-indexed fields"):
            idx.update_metadata({"d1": {"body": "mutated"}})
        with pytest.raises(ValueError, match="non-indexed fields"):
            idx.update_metadata({"d1": {"lang": "de"}}, text_field="body")
        idx.index_documents([{"id": "d_none", "body": None}], text_field="body")
        assert idx.search("none", mode="lexical") == []

    # 5. Failed flush under warm_writer() must abort and release the writer lock cleanly.
    fail = False

    def flaky_tok(s: str):
        if fail:
            raise RuntimeError("tok boom")
        return s.lower().split()

    with Index.open(tmp_path / "warm.db", tokenizer=flaky_tok) as idx:
        idx.index_documents([{"id": "d0", "text": "seed"}])
        idx.flush()
        with pytest.raises(RuntimeError, match="tok boom"), idx.warm_writer():  # noqa: PT012
            idx.index_documents([{"id": "d1", "text": "ok"}])
            idx.search("ok")
            fail = True
            idx.index_documents([{"id": "d2", "text": "boom"}])
        assert idx._lexical._writer is None

    # 6. Search limit/rrf_k validation, empty-docs rerank, and non-NFC highlight must not crash.
    with Index.open(":memory:") as idx:
        idx.index_documents(
            [{"id": "d1", "text": "alpha", "emb": [1.0, 0.0]}], store_int16_embeddings=False
        )
        with pytest.raises(ValueError, match="top_k"):
            idx.search("alpha", query_embedding=[1.0, 0.0], mode="hybrid", top_k=-1)
        with pytest.raises(ValueError, match="rrf_k"):
            idx.search("alpha", query_embedding=[1.0, 0.0], mode="hybrid", rrf_k=0)
        idx.conn.execute("DELETE FROM documents")
        idx.conn.commit()
        assert (
            idx.search(
                "", query_embedding=[1.0, 0.0], mode="semantic", precision="binary", rerank="int16"
            )
            == []
        )

        tricky = "\u0f73 hello " + unicodedata.normalize("NFD", "ééé")
        idx.index_documents([{"id": "u", "text": tricky}])
        assert "<b>hello</b>" in idx.highlight("hello")[0].highlight

    # 7. Concurrent multi-threaded WAL writers must open and flush without database-locked or LockBusy.
    from concurrent.futures import ThreadPoolExecutor

    conc_db = tmp_path / "conc_writers.db"
    with Index.open(conc_db, wal=True) as init:
        init.index_documents([{"id": "seed", "text": "seed"}])

    def _sqlite_writer(prefix: str):
        with Index.open(conc_db, wal=True) as w:
            for i in range(6):
                w.index_documents([{"id": f"{prefix}_{i}", "text": f"{prefix} item {i}"}])

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_sqlite_writer, "t1")
        f2 = pool.submit(_sqlite_writer, "t2")
        f1.result()
        f2.result()

    with Index.open(conc_db, wal=True) as verify:
        assert len(verify.documents) == 13
        assert verify.search("t2 item 5", mode="lexical")[0].id == "t2_5"
