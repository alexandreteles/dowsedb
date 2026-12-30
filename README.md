<p align="center">
    <img src="./docs/images/logo.png" width=250 alt="dowsedb logo"/>
    <h1 align="center">dowsedb</h1>
</p>

``dowsedb``'s purpose is making lexical, dense, and hybrid search fast with low hardware requirements. Documents, queries, and vector embeddings are stored in [SQLite](https://sqlite.org/) (or opt-in `libsql`) as the single source of truth, paired with a unified rebuildable local cache directory (`<db>.dowse/` or `cache_dir=`) holding the [Tantivy](https://github.com/quickwit-oss/tantivy) full-text index and memmapped `.npy`/IVF vector files.

- Lexical search uses [Tantivy](https://github.com/quickwit-oss/tantivy) BM25 with a multilingual analyzer by default (Unicode, diacritic/ligature folding, CJK/Indic scripts), opt-in Snowball stemming (single-language or per-document), custom tokenizer hooks, fuzzy/prefix search, snippets, and highlighting (no SQLite FTS5 shadow tables).
- Semantic search can use binary Hamming distance or int4, int8, int16 (default high-precision storage), or float32 cosine similarity. Use `rerank=True` (shorthand for `"int16"`) to score first-stage candidates with higher precision.
- Hybrid search relies on [Reciprocal Rank Fusion](https://dl.acm.org/doi/10.1145/1571941.1572114) to fuse lexical and semantic search results.

The library is compatible with [Sentence Transformers](https://www.sbert.net/index.html). However, it is also possible to store precomputed embeddings for both queries and documents.

> [!NOTE]
> `dowsedb` started as a fork of [`scrydb`](https://github.com/breuert/scrydb) ([arXiv:2608.24060](https://arxiv.org/abs/2608.24060)) and has since diverged with a rewritten core engine (Tantivy multilingual lexical search, Numba SIMD/IVF memmapped vector sidecars with live delta overlays, multi-precision quantization, and opt-in `libsql`).

## Usage examples

``dowsedb`` can be used interactively as follows:
```python
from dowsedb import Index, SentenceEmbedding

with Index.open("idx.db") as index:
    index.add_model(SentenceEmbedding())
    index.index_documents("corpus.jsonl", id_field="docid", text_field="text")
    results = index.search("some query", mode="hybrid", rerank=True)
```

Batch search for Information Retrieval benchmarks with precomputed embeddings can be run as follows:
```python
import dowsedb

idx = dowsedb.Index.open("./path/to/index.db")

idx.index_documents(
    source="./path/to/corpus.jsonl",
    id_field="docid",
    text_field="text",
    embedding_field="embedding",
    store_int8_embeddings=True,  # opt in to int8 storage alongside binary/int16
)

idx.index_queries(
    source="./path/to/queries.jsonl",
    id_field="qid",
    text_field="text",
    embedding_field="embedding",
    store_int8_embeddings=True,
)

idx.batch_search(mode="lexical").write_trec("./path/to/lexical/run")
idx.batch_search(mode="semantic", precision="binary").write_trec("./path/to/binary/run")
idx.batch_search(mode="semantic", precision="int8").write_trec("./path/to/int8/run")
idx.batch_search(mode="semantic", precision="int16").write_trec("./path/to/int16/run")
idx.batch_search(mode="semantic", precision="binary", rerank=True).write_trec(
    "./path/to/binary-rerank-int16/run"
)
idx.batch_search(mode="hybrid").write_trec("./path/to/hybrid/run")
```

Pass `include_documents=False` to `batch_search()` when you only need IDs and
scores for a TREC run.

Use `idx.update_metadata({"d1": {"reviewed": True}})` to update document
metadata without rebuilding lexical or vector indexes. If you used custom field
names for indexing, pass the same `id_field`, `text_field`, and `embedding_field`.
After many edits, run `idx.optimize()` (or `dowsedb optimize --db idx.db`) to
compact Tantivy segments and memmapped vector/IVF sidecars.

For high-throughput live writes:
- Tantivy commits and reader reloads are deferred automatically until the next
  lexical/hybrid search, `index.flush()`, `index.close()`, or 4,096 buffered docs.
- Group multiple write calls into one atomic SQLite transaction + one Tantivy
  commit with `with index.batch():`, or keep a reusable writer open across
  interleaved write/search loops with `with index.warm_writer():` (or
  `Index.open(..., warm_writer=True)`).
- Pass `wal=True` (`--wal` / `DOWSEDB_WAL=1`) to opt in to SQLite WAL +
  `synchronous=NORMAL`, and `lexical_threads=N` (`--lexical-threads`) to
  override Tantivy indexing threads.

### Search modes, precision, and rerank

`search()`/`batch_search()` take three orthogonal knobs:

- `mode` — `"lexical"` (BM25 via Tantivy), `"semantic"` (vector search), or `"hybrid"` (Reciprocal Rank Fusion of both).
- `precision` — which vector representation `mode="semantic"`/the semantic side of `mode="hybrid"` ranks with: `"binary"` (default), `"int4"`, `"int8"`, `"int16"`, or `"float"`.
- `rerank` — `False` (default), `True` (shorthand for `"int16"`), or an explicit precision (`"binary"`, `"int4"`, `"int8"`, `"int16"`, or `"float"`).

```python
idx.search("some query", mode="lexical")  # BM25
idx.search("some query", mode="lexical", rerank=True)  # BM25 >> Int16/Cosine
idx.search("some query", mode="semantic", precision="binary")  # Binary/Hamming
idx.search("some query", mode="semantic", precision="int4")  # Int4/Cosine (opt-in)
idx.search("some query", mode="semantic", precision="int8")  # Int8/Cosine (opt-in)
idx.search("some query", mode="semantic", precision="int16")  # Int16/Cosine
idx.search("some query", mode="semantic", precision="binary", rerank=True)  # Binary >> Int16/Cosine
idx.search("some query", mode="hybrid", rerank=True)  # Hybrid/RRF
```

If you already have a query vector, pass it to
`idx.search("lung development", mode="hybrid", query_embedding=vector)`.
Use the query encoder that matches the document vectors.

### Multilingual search, fuzzy matching, and custom tokenizers

By default, `Index.open()` uses a language-agnostic multilingual analyzer with
Unicode NFC normalization, Latin diacritic/ligature folding (`Schrodinger` →
`Schrödinger`, `ﬁlter` → `filter`), Greek/Cyrillic/Arabic/Hebrew accent folding,
and CJK/Southeast Asian/Indic script support.

- **Single-language stemming**: pass `language="english"` (or any of Tantivy's 18
  Snowball languages / ISO 639-1 codes such as `"de"`, `"fr"`, `"pt-BR"`).
- **Per-document multilingual stemming** (ideal for mixed-language libraries):
  pass `languages=("en", "de", "fr", "pt")` (or `languages="all"`) on
  `Index.open()` and `lang_field="language"` on `index_documents()`. Settings are
  persisted in SQLite and reloaded automatically on reopen (including `readonly=True`).
- **Custom tokenizers**: pass a `tantivy.TextAnalyzer` or any Python callable
  `fn(text) -> tokens` via `tokenizer=...`.
- **Fuzzy & prefix search**: pass `fuzzy=True` (or `1` / `2` edit distance) and/or
  `prefix=True` to `search()` or `batch_search()` (works in both `"lexical"` and
  `"hybrid"` modes, and via CLI `--fuzzy` / `--prefix`).

```python
with Index.open("papers.db", languages=("en", "de", "pt")) as index:
    index.index_documents(papers, lang_field="language")
    index.search("Forschung")  # matches "Forschungen" (de)
    index.search("Schroedinger", fuzzy=True)  # typo-tolerant author search
    index.search("quant", prefix=True)  # prefix / as-you-type search
```

### Sidecar cache, optimization, and concurrent read-only handles

Only the SQLite database file (`idx.db`) needs to be synced or backed up.
Derived search files live in a single rebuildable local folder (`<db>.dowse/`
by default, or anywhere you choose via `cache_dir=` / `--cache-dir` /
`DOWSEDB_CACHE_DIR` — handy when `idx.db` sits in a cloud-synced folder):

- `<cache>/tantivy/` — Tantivy full-text index.
- `<cache>/vectors/` — versioned memmapped `.npy` arrays, packed int8 SIMD blocks,
  and spherical e-means IVF clusters (automatically built for `int16`/`float`
  when the index has `>= 4,096` documents).

Live edits stay interactive: small upserts are served via an in-memory delta
overlay on top of the memmapped base/IVF index without stalling for an IVF
rebuild, and auto-compact once the delta grows large (or whenever you call
`index.optimize()` in a background task). Deleting the cache folder is always
safe — both Tantivy and vector files rebuild automatically from `idx.db`.

For concurrent search alongside live upserts, open the writer with `wal=True`
and concurrent reader handles with `readonly=True`:

```python
from dowsedb import Index

with Index.open("papers.db", wal=True, cache_dir="/tmp/papers-cache") as writer:
    writer.index_documents(papers)
    writer.optimize()  # compact Tantivy segments + vector/IVF sidecar

with Index.open("papers.db", readonly=True, cache_dir="/tmp/papers-cache") as reader:
    hits = reader.search("lung development", mode="hybrid", rerank=True)
```

For faster approximate `precision="int16"` (or `precision="float"`) search on
large indexes (`>= 4,096` docs), pass `nprobe` (for example `nprobe=64`) to
`search()` or `batch_search()`; omit it for exact search.

### Optional libSQL / Turso backend

Install the `libsql` extra (see [Optional extras](#optional-extras)) to opt in to `libsql` for local files or
Turso embedded replicas (or pass an already-open DB-API connection via `conn=`):

```python
import os
from dowsedb import Index

with Index.open(
    "local.db",
    backend="libsql",
    sync_url=os.environ["TURSO_DATABASE_URL"],
    auth_token=os.environ["TURSO_AUTH_TOKEN"],
) as index:
    index.sync()
    hits = index.search("lung development", mode="hybrid", rerank=True)
```

In the CLI, pass `--backend libsql` (with optional `--sync-url` / `--auth-token`
or `DOWSEDB_BACKEND` / `DOWSEDB_SYNC_URL` / `DOWSEDB_AUTH_TOKEN`).

## Benchmarks

Benchmarked on [`sgoel9/paul_graham_essays`](https://huggingface.co/datasets/sgoel9/paul_graham_essays)
(215 essays chunked into **667** long semantic chunks with [Chonkie](https://github.com/chonkie-inc/chonkie)
`SemanticChunker(chunk_size=4096)` — median 997, max 2,725 tokens; 60 queries)
embedded with [`ibm-granite/granite-embedding-small-english-r2`](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2)
(384-dim, 8,192-token context) on a 6-core Intel Core 5 320 (Linux, Python 3.14, `top_k=10`).
Recall is measured against exact `float64` cosine similarity on the authentic **1× (667 chunks)**
corpus; latency is reported at both **1×** and **10× (6,670 chunks)** where `dowsedb`'s automatic
IVF sidecar (`>= 4,096` docs) activates.

| Engine | Mode / Precision | 1× Single (ms/q) | 10× Single (ms/q) | 10× Batch (ms/q) | Recall@1 (1×) | Recall@10 (1×) |
|---|---|---:|---:|---:|---:|---:|
| **dowsedb** | `binary` | 0.12 | 0.13 | 0.10 | 60.0% | 59.5% |
| **dowsedb** | `int4` | 0.16 | 0.23 | 0.17 | 90.0% | 84.7% |
| **dowsedb** | `int8` | 0.25 | 0.27 | 0.17 | 98.3% | 95.2% |
| **dowsedb** | `int16` (exact / IVF) | 0.15 | 0.33 | 0.19 | 100.0% | 100.0% |
| **dowsedb** | `float` (exact / IVF) | 0.15 | 0.32 | 0.19 | 100.0% | 100.0% |
| **dowsedb** | `binary >> int16` (`rerank=True`) | 0.26 | 0.30 | 0.21 | 100.0% | 99.3% |
| **dowsedb** | `binary >> float` | 0.25 | 0.29 | 0.21 | 100.0% | 99.3% |
| **dowsedb** | `lexical` (Tantivy) | 0.18 | 0.25 | 0.26 | — | — |
| **dowsedb** | `hybrid` (`binary >> int16`) | 0.57 | 0.77 | 0.76 | — | — |
| **scrydb 0.2.0** | `binary` (`sqlite-vec`) | 0.19 | 0.29 | 0.34 | 60.0% | 58.8% |
| **scrydb 0.2.0** | `int8` (`sqlite-vec`) | 0.48 | 3.17 | 3.24 | 88.3% | 91.5% |
| **scrydb 0.2.0** | `float` (`sqlite-vec`) | 0.48 | 3.08 | 3.14 | 100.0% | 100.0% |
| **scrydb 0.2.0** | `binary >> float`\* | 0.43 | 1.82 | 1.89 | 95.0% | 58.8% |
| **scrydb 0.2.0** | `lexical` (FTS5) | 1.41 | 10.02 | 10.71 | — | — |
| **scrydb 0.2.0** | `hybrid` (`binary >> float`) | 2.47 | 13.15 | 13.96 | — | — |
| **ChromaDB 1.5.9** | `float` (HNSW cosine) | 0.59 | 0.69 | 0.30 | 100.0% | 100.0% |

\*Original `scrydb 0.2.0` retrieved only `top_k` first-stage binary candidates before reranking (leaving Recall@10 equal to raw binary); `dowsedb` retrieves `rerank_depth=200` candidates, raising `binary >> int16` / `binary >> float` to 99.3% Recall@10 (98.5% at 10×). For corpora with `>= 4,096` docs (10× above), passing `nprobe=16` on `dowsedb` `int16` lowers latency to **0.22 ms/q** single (**0.13 ms/q** batch) while retaining **100.0% Recall@10** (matching exact `int16` and `float` at 10×).

**Choosing a precision:**
- **Small corpora (up to a few thousand chunks)**: direct `precision="int16"` gives exact 100% Recall@10 and is faster than two-stage `binary >> int16`, since 2-stage candidate lookup overhead outweighs the cheaper 1-bit scan at small sizes.
- **Medium/large corpora (`>= 4,096` chunks)**: `binary >> int16` (`precision="binary", rerank=True`) pulls ahead of exact `int16` while keeping ~98.5–99.3% Recall@10 (and scales best as the corpus grows); alternatively, `precision="int16"` with `nprobe=16` uses IVF probing for even lower latency with near-exact recall.
- **Tight storage budgets**: opt into `int8` (~95% Recall@10, half the size of `int16`) or `int4` (~85% Recall@10, a quarter of `int16`) for single-stage cosine search.

**Indexing & storage (10×, 6,670 chunks, default settings):**

| Engine | Bulk Index | `optimize()` (Tantivy + IVF) | Syncable DB | Rebuildable Sidecar |
|---|---:|---:|---:|---:|
| **dowsedb** (`binary` + `int16` + Tantivy) | 615 ms | 169 ms | 39.3 MB | 19.9 MB (`.dowse/`) |
| **scrydb 0.2.0** (`binary` + `float` + FTS5) | 753 ms | — | 92.7 MB | — |
| **ChromaDB 1.5.9** (`float32` HNSW) | 5,945 ms | — | 188.9 MB | — |

On the 6,670-chunk IVF index, a live 1-document upsert followed immediately by an exact `int16` search completes in **1.12 ms** via `dowsedb`'s in-memory delta overlay (no IVF rebuild).

## Installing

dowsedb is not published to PyPI. Every release is a
[GitHub release](https://github.com/alexandreteles/dowsedb/releases) with a
wheel, an sdist, SHA-256 checksums, a CycloneDX SBOM, and signed build
provenance. Replace `X.Y.Z` with the
[latest release](https://github.com/alexandreteles/dowsedb/releases/latest):

```bash
pip install https://github.com/alexandreteles/dowsedb/releases/download/vX.Y.Z/dowsedb-X.Y.Z-py3-none-any.whl
```

Or with [uv](https://docs.astral.sh/uv/) (faster, and manages the virtualenv for you):

```bash
uv venv && uv pip install https://github.com/alexandreteles/dowsedb/releases/download/vX.Y.Z/dowsedb-X.Y.Z-py3-none-any.whl
# or, inside a uv-managed project:
uv add "dowsedb @ https://github.com/alexandreteles/dowsedb/releases/download/vX.Y.Z/dowsedb-X.Y.Z-py3-none-any.whl"
```

### Verify a release

Download the wheel from the release page and check that GitHub Actions built it
from this repository on a GitHub-hosted runner:

```bash
gh attestation verify dowsedb-X.Y.Z-py3-none-any.whl --repo alexandreteles/dowsedb \
  --signer-workflow alexandreteles/dowsedb/.github/workflows/build.yml --deny-self-hosted-runners
```

Add `--predicate-type https://cyclonedx.org/bom` to verify the SBOM attestation.
Each release also lists the commit to pass to `--source-digest`.

### Try the CLI without installing (uvx)

[`uvx`](https://docs.astral.sh/uv/guides/tools/) runs the `dowsedb` command-line
tool (`index`/`search`/`batch-search`/`auto` — see the [Docker](#docker)
section below for the full reference) in a throwaway environment, no venv or
persistent install needed:

```bash
WHEEL=https://github.com/alexandreteles/dowsedb/releases/download/vX.Y.Z/dowsedb-X.Y.Z-py3-none-any.whl
uvx --from "$WHEEL" dowsedb index --documents corpus.jsonl --queries queries.jsonl --db idx.db
uvx --from "$WHEEL" dowsedb search "some query" --db idx.db --mode hybrid --rerank float
uvx --from "$WHEEL" dowsedb batch-search --db idx.db --mode hybrid --output run.trec
```

Since dowsedb has no compiled artifacts of its own, `uvx` just downloads the
wheel and its dependencies into
its cache — no build step at all.

## Docker

No local Python install needed: the [`Dockerfile`](./Dockerfile) builds a
Linux image with dowsedb already installed, driven by a bundled `dowsedb`
CLI. Everything it reads and writes -- input JSONL, the SQLite index, TREC
run files -- lives under `/data`, so bind-mount a host directory there.

```bash
docker build -t dowsedb .
```

Drop `documents.jsonl` (and, optionally, `queries.jsonl`) into `./data` and
run the image with no arguments: it indexes whatever's present into
`./data/index.db`, then either batch-searches the stored queries into
`./data/run.trec` or -- if there's nothing to index and no stored queries --
tells you what it's waiting for.

```bash
docker run --rm -v "$PWD/data":/data dowsedb
```

If `./data/index.db` already exists (say, you built it locally, or a
previous run produced it), the same command re-uses it: skips indexing
whatever source files aren't present and searches straight away. To query
an existing index ad hoc instead of running a full batch, override the
default command:

```bash
docker run --rm -v "$PWD/data":/data dowsedb search "some query" --mode hybrid --rerank float
```

Every option is also settable as a `DOWSEDB_*` environment variable (handy
for `docker run -e`), and the JSONL id-field names for documents/queries
default to `docid`/`qid`-style overrides when they differ from `id`:

```bash
docker run --rm -v "$PWD/data":/data \
  -e DOWSEDB_DOC_ID_FIELD=docid -e DOWSEDB_QUERY_ID_FIELD=qid \
  -e DOWSEDB_MODEL=mixedbread-ai/mxbai-embed-large-v1 \
  -e DOWSEDB_MODE=hybrid -e DOWSEDB_RERANK=float \
  dowsedb
```

Run `docker run --rm dowsedb --help` (or `... <subcommand> --help`) for the
full `index`/`search`/`batch-search`/`auto` reference, or see the
module docstring in [`src/dowsedb/cli.py`](./src/dowsedb/cli.py).

Notes:

- **Dense/hybrid search** (`sentence-transformers`) isn't in the image by
  default -- build with `--build-arg EXTRAS=all` (or `dense`) to add it.
  This installs the CPU-only `torch` build so the image doesn't pull in
  multi-gigabyte CUDA packages it can't use.
- **Multi-platform**: build once for both Intel/AMD and Apple
  Silicon/ARM hosts (each running natively, no QEMU emulation) with
  `docker buildx build --platform linux/amd64,linux/arm64 -t dowsedb .`
- **Plain Python access**: `docker run --rm -it -v "$PWD/data":/data --entrypoint python3 dowsedb`
  drops into an interpreter with `dowsedb` importable.

For embedded inputs, the CLI stores binary and int16 vectors by default.
Pass `--no-store-int16` to `index` or `auto` to omit the int16 copy for
documents and stored queries. Add `--store-full`, `--store-int8`, or
`--store-int4` to store float32, int8, or int4 copies as well.

## Development / editable installs

```bash
git clone <repo>
cd dowsedb
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
pytest
```

Or with uv:

```bash
git clone <repo>
cd dowsedb
uv venv
uv pip install -e ".[all]"
uv run pytest
```

`uv run` picks up `.venv` automatically, so there's no `source .venv/bin/activate`
step — any command after it (`uv run pytest`, `uv run python -m dowsedb.cli --help`,
`uv run python your_script.py`) runs inside the project's venv.

To build HTML API documentation locally with `pdoc3`:

```bash
uv pip install -e ".[docs]"
uv run --no-project --python .venv pdoc --html --output-dir docs dowsedb
```

Open `docs/dowsedb/index.html` in a browser to read the generated reference.

## Configuring local embedding inference

`SentenceEmbedding` accepts keyword-only `device`, `backend`, `revision` and
`model_kwargs` for the installed Sentence Transformers runtime. Its
`batch_size` controls how many texts the encoder processes together,
independently of the SQLite write batch. `max_seq_length` limits input
tokens. `truncate_dim` controls the size of the output vector.

For example, `SentenceEmbedding(device="cuda", batch_size=32)` reuses one
lazily loaded model for both documents and queries. Reduced precision and
alternate backends require support from the chosen model and runtime.
Changing input length or model numerics can change retrieval results.

## Optional extras

Add extras to the release wheel URL, for example
`pip install "dowsedb[dense] @ https://github.com/alexandreteles/dowsedb/releases/download/vX.Y.Z/dowsedb-X.Y.Z-py3-none-any.whl"`
(the same requirement works with `uv pip install`):

- `dense` — dense/hybrid search via `sentence-transformers`
- `docs` — HTML API documentation via `pdoc3`
- `eval` — `Run.to_dataframe()` via `pandas`
- `libsql` — opt-in `libsql` backend for Turso embedded replicas
- `all` — `dense` + `eval`


## Attribution

`dowsedb` builds on the original API design and evaluation workflow introduced by Timo Breuer's [`scrydb`](https://github.com/breuert/scrydb) ([`scrydb-eval`](https://github.com/breuert/scrydb-eval/), [Hugging Face](https://huggingface.co/datasets/breuert/scrydb-eval)). If you reference the original paper:

```bibtex
@misc{scrydb2026,
      title={SQLite is Enough. Lexical, Semantic, and Hybrid Search with scrydb},
      author={Timo Breuer},
      year={2026},
      eprint={2608.24060},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2608.24060}
}
```
