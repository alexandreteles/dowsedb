"""Measure the exact APIs on SciFact, including edit costs and exported TREC bytes."""
import argparse
import hashlib
import json
import random
import shutil
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from prepare import scifact_queries
from scrydb import Index, SentenceEmbedding, Snapshot


def timed(call, *args, **kwargs):
    start = perf_counter()
    result = call(*args, **kwargs)
    return perf_counter() - start, result


def compare(name, **variants):
    rng = random.Random(42)
    reference = None
    for trial in range(5):
        order = list(variants)
        rng.shuffle(order)
        for label in order:
            elapsed, result = variants[label]()
            if reference is None:
                reference = result
            assert result == reference, (name, label)
            print(json.dumps(dict(case=name, method=label, trial=trial, seconds=elapsed)), flush=True)


def read_documents(index, docs):
    return [index.documents[d["id"]] for d in docs]


def index_jsonl(path, id_field, fast_json):
    with TemporaryDirectory() as tmp, Index.open(Path(tmp) / "index.db", fast_json=fast_json) as index:
        elapsed, _ = timed(index.index_documents, path, id_field=id_field)
        vectors = {key: value.tobytes() for key, value in index.document_embeddings.items()}
        return elapsed, (dict(index.documents), vectors)


def retrieval(tmp, live, docs):
    options = dict(mode="semantic", rerank="float", rerank_depth=150, top_k=100)
    Snapshot.build(live, tmp / "exact")
    with Snapshot.open(tmp / "exact") as frozen, Index.open(live.db_path, fast_json=False) as stdlib:
        compare("exact rerank", live=partial(timed, live.batch_search, **options),
                snapshot=partial(timed, frozen.batch_search, **options))
        compare("read documents", stdlib=partial(timed, read_documents, stdlib, docs),
                msgspec=partial(timed, read_documents, live, docs))
        compare("lexical top 100", stdlib=partial(timed, stdlib.batch_search, top_k=100),
                msgspec=partial(timed, live.batch_search, top_k=100))

    def trec(include_documents):
        path = tmp / "timed.trec"
        start = perf_counter()
        live.batch_search(**options, include_documents=include_documents).write_trec(path)
        elapsed = perf_counter() - start
        return elapsed, hashlib.sha256(path.read_bytes()).digest()

    compare("TREC", full=partial(trec, True), scores=partial(trec, False))


def interactive(live, queries, model):
    encoder = SentenceEmbedding(model, device="cpu", truncate_dim=384, query_prompt="{query}",
                                max_seq_length=128, batch_size=32)
    live.add_model(encoder)
    texts = [q["text"] for q in queries[:16]]
    encoder.encode_queries(texts[:1])
    setup, vectors = timed(lambda: [encoder.encode_queries([t])[0] for t in texts])
    print(json.dumps(dict(case="encode 16 once", seconds=setup)), flush=True)

    def search(embeddings):
        return [live.search(t, mode="hybrid", rerank=True, rerank_depth=150, query_embedding=v)
                for t, v in zip(texts, embeddings)]

    compare("16 hybrid queries", model=partial(timed, search, [None] * len(texts)),
            supplied=partial(timed, search, vectors))


def edits(scratch, docs, vectors):
    rows = [dict(d, reviewed=True, emb=v) for d, v in zip(docs[:1024], vectors)]
    patches = {row["id"]: {"reviewed": True} for row in rows}

    def edit(patch):
        path = scratch.with_name("edit.db")
        shutil.copyfile(scratch, path)
        with Index.open(path) as index:
            if patch:
                elapsed, _ = timed(index.update_metadata, patches)
            else:
                elapsed, _ = timed(index.index_documents, rows, batch_size=128, store_int8_embeddings=True)
            return elapsed, read_documents(index, rows)

    compare("1024 metadata edits", replace=partial(edit, False), patch=partial(edit, True))
    rng = random.Random(23)
    with Index.open(scratch) as index:
        for n in range(3):
            changed = rng.sample(docs, len(docs) // 4)
            index.index_documents((dict(d, text=d["text"] + f" Revision {n}.") for d in changed), batch_size=16)
    compact = scratch.with_name("compact.db")
    shutil.copyfile(scratch, compact)
    with Index.open(scratch) as before, Index.open(compact) as after:
        elapsed, _ = timed(after.optimize_fts)
        print(json.dumps(dict(case="optimize once", seconds=elapsed)), flush=True)
        compare("BM25 after edits", before=partial(timed, before.batch_search, top_k=10),
                after=partial(timed, after.batch_search, top_k=10))


def measure(root, source, tmp, model):
    docs = json.loads((root / "docs.json").read_text())
    vectors = np.load(root / "docs.npy", mmap_mode="r")
    queries = scifact_queries(source)
    embedded = tmp / "embedded.jsonl"
    with embedded.open("w", encoding="utf-8") as output:
        for doc, vector in zip(docs[:1024], vectors):
            print(json.dumps(dict(doc, emb=vector.tolist()), ensure_ascii=False), file=output)
    for path, key in ((source / "corpus.jsonl", "_id"), (embedded, "id")):
        compare(f"index {path.name}", stdlib=partial(index_jsonl, path, key, False),
                msgspec=partial(index_jsonl, path, key, True))
    scratch = tmp / "queries.db"
    shutil.copyfile(root / "live.db", scratch)
    with Index.open(scratch) as live:
        live.index_queries(dict(q, emb=v) for q, v in zip(queries, np.load(root / "queries.npy")))
        retrieval(tmp, live, docs)
        interactive(live, queries, model)
    edits(scratch, docs, vectors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("extracted_scifact", type=Path)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        measure(args.fixture, args.extracted_scifact, Path(tmp), args.model)
