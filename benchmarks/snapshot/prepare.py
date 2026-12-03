"""Generate the shared SciFact or GloVe fixture and both engines' persistent indexes."""
import argparse
import csv
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np

from scrydb import Index, SentenceEmbedding, Snapshot


def records(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def scifact_queries(source):
    with (source / "qrels/test.tsv").open() as stream:
        judged = {r["query-id"] for r in csv.DictReader(stream, delimiter="\t")}
    chosen = set(random.Random(42).sample(sorted(judged), 96))
    return [dict(id=r["_id"], text=r["text"]) for r in records(source / "queries.jsonl") if r["_id"] in chosen]


def scifact(source, model):
    queries = [q["text"] for q in scifact_queries(source)]
    docs = [dict(id=r["_id"], title=r["title"], text=r["text"]) for r in records(source / "corpus.jsonl")]
    encoder = SentenceEmbedding(model, device="cpu", truncate_dim=384, query_prompt="{query}",
                                max_seq_length=128, batch_size=32)
    return docs, encoder.encode_documents([d["text"] for d in docs]), encoder.encode_queries(queries)


def glove(source):
    import h5py

    with h5py.File(source) as data:
        vectors = np.pad(data["train"][:100_000], ((0, 0), (0, 4)))
        queries = np.pad(data["test"][:96], ((0, 0), (0, 4)))
    docs = [dict(id=str(i), title=f"GloVe {i}", text=f"Vector {i}") for i in range(len(vectors))]
    return docs, vectors, queries


def build_chroma(client, depth, docs, vectors):
    config = dict(space="cosine", ef_construction=128, ef_search=depth, max_neighbors=16, num_threads=1)
    collection = client.create_collection(f"cosine-{depth}", embedding_function=None, configuration={"hnsw": config})
    for start in range(0, len(docs), 512):
        rows = docs[start:start + 512]
        collection.add(ids=[d["id"] for d in rows], embeddings=vectors[start:start + len(rows)],
                       documents=[d["text"] for d in rows], metadatas=[{"title": d["title"]} for d in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["scifact", "glove"])
    parser.add_argument("source", type=Path, help="Extracted SciFact directory or glove-100-angular.hdf5")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()
    root = args.output
    root.mkdir()
    docs, vectors, queries = scifact(args.source, args.model) if args.dataset == "scifact" else glove(args.source)
    np.save(root / "docs.npy", vectors)
    np.save(root / "queries.npy", queries)
    (root / "docs.json").write_text(json.dumps(docs))
    with Index.open(root / "live.db") as index:
        index.index_documents((dict(d, emb=v) for d, v in zip(docs, vectors)), batch_size=512, store_int8_embeddings=True)
        start = perf_counter()
        Snapshot.build(index, root / "release", ann=True)
        print(f"Snapshot build: {perf_counter() - start:.3f} s")
    import chromadb

    client = chromadb.PersistentClient(path=str(root / "chroma"))
    for depth in (64, 128):
        build_chroma(client, depth, docs, vectors)
