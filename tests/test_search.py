import sqlite3

import numpy as np
import pytest

from scrydb import Index, MigrationRequiredError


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
                "text": f"cats and dogs number {i}" if i % 2 == 0 else f"cars and planes number {i}",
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


@pytest.mark.parametrize("precision", ["binary", "int4", "int8", "int16", "float"])
def test_semantic_search_ranks_query_id_first(index, precision):
    run = index.batch_search(mode="semantic", precision=precision)
    results = run["q0"]
    assert results[0].id == "d0"


def test_semantic_rerank_of_itself_raises(index):
    with pytest.raises(ValueError):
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
        idx.index_documents([
            {"id": "sign-match", "text": "one", "emb": [1, 8, 1, 1, 1, 1, 1, 1]},
            {"id": "cosine-match", "text": "two", "emb": [8, -1, 1, 1, 1, 1, 1, 1]},
        ])
        idx.index_queries([{"id": "q", "emb": [8, 1, 1, 1, 1, 1, 1, 1]}])
        options = dict(mode="semantic", top_k=1, rerank=True)
        assert idx.batch_search("q", rerank_depth=1, **options)["q"][0].id == "sign-match"
        assert idx.batch_search("q", rerank_depth=2, **options)["q"][0].id == "cosine-match"


def test_legacy_rerank_aliases_match_new_names(index):
    legacy = index.batch_search(mode="lexical", rerank="hamming")
    modern = index.batch_search(mode="lexical", rerank="binary")
    assert [r.id for r in legacy["q0"]] == [r.id for r in modern["q0"]]

    legacy = index.batch_search(mode="lexical", rerank="cosine")
    modern = index.batch_search(mode="lexical", rerank="float")
    assert [r.id for r in legacy["q0"]] == [r.id for r in modern["q0"]]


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
        qid, q0, docid, rank, score, tag = line.split()
        assert q0 == "Q0"
        assert tag == "test"

    pd = pytest.importorskip("pandas")
    df = run.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert {"query_id", "rank", "id"}.issubset(df.columns)


def test_snapshot_keeps_the_published_search_results(index, tmp_path):
    from scrydb import Snapshot

    query = [1.0, 0.0001] + [0.0] * (DIM - 2)
    index.index_documents([
        {"id": "near", "text": "nearby", "emb": [1.0] + [0.0] * (DIM - 1)},
        {"id": "match", "text": "exact", "emb": query},
    ], store_int4_embeddings=True, store_int8_embeddings=True, store_full_embeddings=True)
    options = dict(mode="hybrid", rerank="int16")
    index.update_metadata({"d0": {"limit": float("inf")}})
    with pytest.raises(ValueError):
        index.update_metadata({"d0": {"tag": "x"}}, id_field="docid")
    expected = index.batch_search("q0", **options)
    expected_by_precision = {
        p: index.batch_search("q0", mode="semantic", precision=p)["q0"]
        for p in ("binary", "int4", "int8", "int16", "float")
    }
    snap_dir = tmp_path / "generations" / "first"
    Snapshot.build(index, snap_dir)
    index.update_metadata({"d0": {"reviewed": True}})
    index.optimize_fts()
    assert index.documents["d0"]["reviewed"] is True

    with Snapshot.open(snap_dir) as reader:
        hit, = reader.search("", query_embedding=query, mode="semantic", precision="int16", top_k=1)
        assert hit.id == "match"
        hit_f32, = reader.search("", query_embedding=query, mode="semantic", precision="float", top_k=1)
        assert hit_f32.id == "match"
        for precision, expected_hits in expected_by_precision.items():
            assert reader.batch_search("q0", mode="semantic", precision=precision)["q0"] == expected_hits
        assert reader.documents["d0"]["limit"] == float("inf")
        assert reader.search("cats and dogs", query_embedding=_vec(0), **options) == expected["q0"]
        assert "reviewed" not in reader.documents["d0"]
        scores = reader.batch_search("q0", include_documents=False, **options)
        expected.write_trec(tmp_path / "full.run")
        scores.write_trec(tmp_path / "scores.run")
        assert (tmp_path / "scores.run").read_bytes() == (tmp_path / "full.run").read_bytes()
        with pytest.raises(sqlite3.OperationalError):
            reader.update_metadata({"d0": {"reviewed": False}})


def test_conversion_preserves_search_and_later_updates(tmp_path):
    import gzip
    from pathlib import Path

    old = tmp_path / "old.db"
    fixture = Path(__file__).with_name("data") / "legacy.db.gz"
    old.write_bytes(gzip.decompress(fixture.read_bytes()))
    with pytest.raises(MigrationRequiredError, match=r"Index\.migrate"):
        Index.open(old)

    target = Index.migrate(old)
    options = dict(mode="semantic", precision="float", top_k=1)
    with Index.open(target) as reader, Index.open(target) as writer:
        assert [hits[0].id for hits in reader.batch_search(**options).values()] == ["a", "b"]
        # rerank=True falls back to float on migrated float-only indexes.
        assert reader.batch_search("q", mode="semantic", precision="binary", rerank=True, top_k=1)["q"][0].id == "a"
        writer.index_documents(
            [{"id": "a", "text": "revised", "emb": _vec(1)}, {"id": "c", "text": "gamma", "emb": _vec(0)}],
            store_full_embeddings=True,
            store_int16_embeddings=False,
        )
        assert reader.batch_search(**options)["q"][0].id == "c"
        assert [h.id for h in reader.search("revised", mode="lexical")] == ["a"]
    assert old.read_bytes() == gzip.decompress(fixture.read_bytes())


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
        hit, = idx.search("", query_embedding=[5.0, 1.0] + [0.1] * 9, mode="semantic", precision="int4", top_k=1)
        assert hit.id == "d1"
        assert "int4_similarity" in hit
        with pytest.raises(sqlite3.DatabaseError):
            idx.index_documents([{"id": "d3", "text": "c", "emb": [1.0] * 12}], store_int16_embeddings=False)
        with pytest.raises(sqlite3.DatabaseError):
            idx.search("", query_embedding=[1.0] * 12, mode="semantic", precision="binary")
        with pytest.raises(sqlite3.DatabaseError):
            idx.search("", query_embedding=[1.0] * 12, mode="semantic", precision="int4")


def test_large_snapshot_exact_and_nprobe_search(tmp_path):
    from scrydb import Snapshot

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
    snap_dir = tmp_path / "large_snap"
    with Index.open(db_path) as idx:
        idx.index_documents(docs, batch_size=1000)
        idx.index_queries(queries)
        expected = idx.batch_search(mode="semantic", precision="int16", top_k=10, include_documents=False)
        Snapshot.build(idx, snap_dir)

    with Snapshot.open(snap_dir) as reader:
        # Default int16 exact search (single & batch) matches live Index bit-for-bit, including ties.
        exact_batch = reader.batch_search(mode="semantic", precision="int16", top_k=10, include_documents=False)
        assert exact_batch == expected
        for q in queries:
            exact_one = reader.search("", query_embedding=q["emb"], mode="semantic", precision="int16", top_k=10)
            assert [(h.id, h.cosine_similarity) for h in exact_one] == [
                (h.id, h.cosine_similarity) for h in expected[q["id"]]
            ]
        # nprobe >= cluster count matches exact search.
        full_probe = reader.batch_search(
            mode="semantic", precision="int16", top_k=10, include_documents=False, nprobe=10_000
        )
        assert full_probe == expected
        # Approximate nprobe returns sorted hits and agrees between single and batch search.
        approx_batch = reader.batch_search(
            mode="semantic", precision="int16", top_k=10, include_documents=False, nprobe=4
        )
        for q in queries:
            approx_one = reader.search(
                "", query_embedding=q["emb"], mode="semantic", precision="int16", top_k=10, nprobe=4
            )
            assert approx_one
            assert [(h.id, h.cosine_similarity) for h in approx_one] == [
                (h.id, h.cosine_similarity) for h in approx_batch[q["id"]]
            ]
        for bad in (0, -1, True):
            with pytest.raises(ValueError):
                reader.search("", query_embedding=queries[0]["emb"], mode="semantic", precision="int16", nprobe=bad)
            with pytest.raises(ValueError):
                reader.batch_search(mode="semantic", precision="int16", nprobe=bad)
