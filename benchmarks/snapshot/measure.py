"""Time the public retrieval APIs against the same vectors. Write one JSON record per trial."""
import json
import random
import sqlite3
import sys
from contextlib import closing
from functools import partial
from pathlib import Path
from time import perf_counter

import chromadb
import msgspec
import numpy as np
import vectorlite_py

from scrydb import Index, Snapshot


def chroma_query(collection, vectors):
    return collection.query(query_embeddings=np.atleast_2d(vectors), n_results=10,
                            include=["documents", "metadatas", "distances"])


def chroma_hits(result):
    return [dict(id=i, document=dict(id=i, title=m["title"], text=t))
            for i, m, t in zip(result["ids"][0], result["metadatas"][0], result["documents"][0])]


def load_vectorlite(conn, root, dimensions):
    vectors = np.load(root / "docs.npy", mmap_mode="r")
    conn.enable_load_extension(True)
    conn.load_extension(vectorlite_py.vectorlite_path())
    conn.enable_load_extension(False)
    conn.execute(f"CREATE VIRTUAL TABLE ann USING vectorlite(embedding float32[{dimensions}] cosine, "
                 f"hnsw(max_elements={len(vectors)},ef_construction=128,M=16,random_seed=100))")
    conn.execute("ATTACH DATABASE ? AS live", ((root / "live.db").resolve().as_uri() + "?mode=ro",))
    # prepare.py inserts the documents in vector order into a new database.
    conn.executemany("INSERT INTO ann(rowid,embedding) VALUES(?,?)",
                     ((i, v.tobytes()) for i, v in enumerate(vectors, 1)))
    conn.commit()


def vectorlite_query(conn, depth, vector):
    rows = conn.execute("SELECT d.id,d.payload,a.distance FROM ann AS a CROSS JOIN live.documents AS d "
                        "WHERE knn_search(a.embedding,knn_param(?,10,?)) AND d.rowid=a.rowid ORDER BY a.distance",
                        (vector.tobytes(), depth))
    return [dict(id=i, document=msgspec.json.decode(p), cosine_similarity=1.0 - dist) for i, p, dist in rows]


def measure_singles(method, unpack, queries, truth, docs):
    samples, recalls = [], []
    for vector, expected in zip(queries, truth):
        start = perf_counter()
        result = method(vector)
        samples.append(perf_counter() - start)
        hits = unpack(result)
        assert len(hits) == 10 and all(h["document"] == docs[h["id"]] for h in hits)
        recalls.append(len(expected.intersection(h["id"] for h in hits)) / 10)
    return dict(times=samples, recall=float(np.mean(recalls)))


def measure_batch(method, queries):
    start = perf_counter()
    result = method(queries)
    elapsed = perf_counter() - start
    rows = result["ids"] if isinstance(result, dict) else result
    assert len(rows) == len(queries) and all(len(row) == 10 for row in rows)
    return dict(elapsed=elapsed)


def benchmark(root, live, snapshot, conn):
    docs = {d["id"]: d for d in json.loads((root / "docs.json").read_text())}
    queries = np.load(root / "queries.npy")
    client = chromadb.PersistentClient(path=str(root / "chroma"))
    load_vectorlite(conn, root, queries.shape[1])

    def exact(v):
        return live.search("", mode="semantic", precision="float", query_embedding=v)

    def rerank(index, v):
        return index.search("", mode="semantic", rerank="float", rerank_depth=150, query_embedding=v)

    truth = [{h.id for h in exact(v)} for v in queries]
    singles = {"exact": exact, "live_rerank": partial(rerank, live), "snapshot_rerank": partial(rerank, snapshot)}
    batches = {}
    for depth in (64, 128):
        collection = client.get_collection(f"cosine-{depth}", embedding_function=None)
        assert collection.configuration["hnsw"]["ef_search"] == depth
        singles[f"chroma_{depth}"] = partial(chroma_query, collection)
        singles[f"snapshot_{depth}"] = partial(snapshot.nearest, search_depth=depth)
        singles[f"vectorlite_{depth}"] = partial(vectorlite_query, conn, depth)
        batches[f"chroma_batch_{depth}"] = partial(chroma_query, collection)
        batches[f"snapshot_batch_{depth}"] = partial(snapshot.nearest_batch, search_depth=depth)
    run_trials(root.name, singles, batches, queries, truth, docs)


def run_trials(label, singles, batches, queries, truth, docs):
    for method in singles.values():
        for vector in queries[:8]:
            method(vector)
    for method in batches.values():
        method(queries)
    rng = random.Random(23)
    for trial in range(5):
        order = list(singles) + list(batches)
        rng.shuffle(order)
        for name in order:
            if name in batches:
                result = measure_batch(batches[name], queries)
            else:
                unpack = chroma_hits if name.startswith("chroma") else list
                result = measure_singles(singles[name], unpack, queries, truth, docs)
            print(json.dumps(dict(dataset=label, trial=trial, method=name, **result)), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        root = Path(arg)
        with Index.open(root / "live.db") as live, Snapshot.open(root / "release") as snapshot:
            with closing(sqlite3.connect(":memory:", uri=True)) as conn:
                benchmark(root, live, snapshot, conn)
