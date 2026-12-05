# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`scrydb` is a Python library + CLI for lexical (FTS5/BM25), semantic (Numba exact search over SQLite), and hybrid (RRF) search where the raw documents, their embeddings, and the lexical index all live in **one SQLite file**. It targets Information Retrieval benchmarking (TREC run files) as much as interactive use.

## Commands

```bash
uv venv && uv pip install -e ".[all]"   # or: python -m venv .venv && pip install -e ".[all]"
uv run pytest                           # full suite
uv run pytest tests/test_search.py::test_hybrid_search_combines_lexical_and_semantic
uv run pytest -k "semantic and rerank"
uv run python -m scrydb.cli --help      # CLI without reinstalling

python -m build && twine check --strict dist/*   # what CI's build job runs
docker build -t scrydb .                          # add --build-arg EXTRAS=all for dense search
```

CI (`.github/workflows/ci.yml`) installs the **built package**, not the source tree (`pip install ".[eval,test]"`), across Python 3.11–3.15 on Linux/macOS/Windows (defaulting to Python 3.15 via `.python-version`). Two consequences: code must stay 3.11-compatible (`from __future__ import annotations` everywhere), and anything the package needs at runtime must be declared in `pyproject.toml`/`MANIFEST.in`, not merely present in the repo.

Releases are tag-driven (`v*` → PyPI via trusted publishing); the workflow hard-fails if the tag doesn't match `project.version` in `pyproject.toml`, so bump the version in the same commit you tag.

## Architecture

Core packages and modules: `src/scrydb/core.py` (`Index` public facade), `src/scrydb/models.py` (`SearchResult`, `Run`, `SentenceEmbedding`), `src/scrydb/snapshot.py` (`Snapshot` read-only mapped generations), `src/scrydb/storage/` (`sqlite.py`, `tables.py`, `vectors.py`, `indexing.py`, `migration.py`), `src/scrydb/search/` (`precision.py`, `lexical.py`, `queries.py`, `pipeline.py`), `src/scrydb/vector/` (`parallel.py`, `kernels.py`, `int4.py`, `packed.py`, `hamming.py`, `ivf.py`, `ivf_build.py`, `ivf_search.py`, `matrix.py`), `src/scrydb/cli.py` (thin argparse wrapper), and `src/scrydb/__init__.py` (re-exports `Index`, `Run`, `SearchResult`, `SentenceEmbedding`, `Snapshot`, `MigrationRequiredError`).

### The precision abstraction

Each stored precision has a score field: `hamming_distance` (`binary`), `int4_similarity` (`int4`), `int8_similarity` (`int8`), or `cosine_similarity` (`int16` and `float`). By default, `index_documents()`/`index_queries()` store `binary` and `int16` (`store_int16_embeddings=True`, `store_full_embeddings=False`); `document_embeddings`/`query_embeddings` map to `int16` while `_float`/`_int16`/`_int8`/`_int4`/`_binary` select specific precisions.

`precision=`/`rerank=` both normalize through `normalize_precision`/`resolve_rerank`, which accept the v0.1.x aliases `"hamming"`→`binary` and `"cosine"`→`float`; `rerank=True` selects `"int16"` (falling back to `"float"` on float-only indexes). Tests pin these aliases — don't drop them.

### Schema

- `documents` / `queries` — `(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL)`, the full row as JSON
- `documents_fts` — FTS5 virtual table, `tokenize='porter'`, aligned to `documents.rowid`
- `scry_vectors` — `(name TEXT PRIMARY KEY, dim INTEGER NOT NULL)`, recording each vector table's true dimension
- `vec_{documents,queries}_{binary,int4,int8,int16,float}` — created **lazily** by `ensure_vector_table` on first vector of that precision, because the dimension isn't known until then. A table's dim is fixed by whichever call created it.

Vector rows and `documents_fts` rows share the payload `rowid`. Keep that rowid stable when updating a document or query.

### Query pipeline

`search()` (one query string) and `batch_search()` (stored query ids → `Run`) are deliberate near-duplicates sharing the same private stages: `_lexical_rank` → `_semantic_rank` → `_rerank_vec` → `_reciprocal_rank_fusion` → `_materialize`. Changes to ranking behavior usually need editing **both** entry points.

Invariants worth preserving:

- Every ranker's score is **higher-is-better**. `_lexical_rank` negates FTS5's `bm25()` for this reason.
- Stages pass `(doc_id, extra_dict)` pairs; `_rerank_vec` merges the rerank stage's fields *on top of* the base stage's, so a reranked result carries both stages' fields. `Run._score()` selects `rrf_score` when present and otherwise uses the most recently added recognized score field so eval tools (which read only the TREC SCORE column) always score by the final ranking stage.
- `_batch_query_inputs` / `_query_vectors` prefer a *stored* query embedding over re-encoding the text, so a query searched at `precision="binary"` needs neither a float vector nor a model. This is what makes benchmark reproduction exact.
- Free-form query text goes through `_as_or_query`, an allowlist (`\w+` terms, quoted and OR-joined) rather than a blocklist of FTS5 metacharacters. `raw=True` opts out for callers writing FTS5 syntax themselves.

### Extension loading

Dense search uses SQLite tables and Numba; IVF snapshot clustering lazily uses `faiss-cpu`'s spherical e-means, and no loadable SQLite extension is required. `Index.open(..., vec_ext_path=None)` remains accepted for backward compatibility.

### Model plug-in point

`SentenceEmbedding` is just a `encode_documents`/`encode_queries` pair with a lazily-imported `sentence-transformers` model. `Index` never imports it directly — any object with that interface works via `add_model()`. `sentence-transformers` is an optional extra (`[dense]`); keep it out of the import path of anything the base install must run.

### CLI

`cli.py` mirrors the library API as `index` / `search` / `batch-search` / `auto`. Every option is settable via flag or `SCRYDB_*` env var (flag wins), because the Docker image is configured with `docker run -e`. `auto` is the image's default `CMD`: it indexes whatever JSONL files exist under `/data`, then batch-searches stored queries or answers `SCRYDB_QUERY`. New options should follow the flag-plus-env-var pattern and be reflected in the Docker section of `README.md` and `cli.py`'s module docstring.

## Conventions

- Public API surface is documented in `core.py`'s module docstring and mirrored in `README.md` — when the `mode`/`precision`/`rerank` vocabulary changes, update both.
- Comments in this codebase explain *why* (the rowid/upsert coupling, the score-field priority, int8 normalization). Match that: explain the constraint, not the syntax.
- `SearchResult` is a `Mapping` with attribute access; `Run` is a `dict` subclass. Both are intentionally thin so results drop straight into pandas/JSON.
