# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`dowsedb` is a Python library + CLI for lexical (Tantivy/BM25), semantic (Numba exact/IVF search over SQLite), and hybrid (RRF) search where raw documents, queries, and embeddings live in SQLite (or opt-in `libsql`) as the single source of truth, paired with a unified rebuildable local sidecar directory (`<db>.dowse/` or `cache_dir=`) holding `tantivy/` and versioned memmapped `vectors/`. It targets both interactive local-first apps and Information Retrieval benchmarking (TREC run files).

## Commands

```bash
uv venv && uv pip install -e ".[all]"   # or: python -m venv .venv && pip install -e ".[all]"
uv run pytest                           # full suite
uv run pytest tests/test_search.py::test_hybrid_search_combines_lexical_and_semantic
uv run pytest -k "semantic and rerank"
uv run python -m dowsedb.cli --help      # CLI without reinstalling

uv build && twine check --strict dist/*          # what CI's build job runs
docker build -t dowsedb .                          # add --build-arg EXTRAS=all for dense search
```

CI (`.github/workflows/ci.yml`) installs the **built package**, not the source tree (`uv pip install --no-deps .` after the guarded dependencies), across Python 3.11–3.15 on Linux/macOS/Windows (defaulting to Python 3.15 via `.python-version`). Two consequences: code must stay 3.11-compatible (`from __future__ import annotations` everywhere), and anything the package needs at runtime must be declared in `pyproject.toml`/`MANIFEST.in`, not merely present in the repo.

Nothing is published to PyPI. Releases are automated by semantic-release (`.releaserc.json`) from Conventional Commits on `main`: `fix:`/`perf:` → patch, `feat:` → minor, `BREAKING CHANGE` → major. Do not bump `project.version` or push tags by hand; the release job rewrites `pyproject.toml`, commits `chore(release): X.Y.Z [skip ci]`, tags `vX.Y.Z`, and creates the GitHub release.

Every dependency CI installs passes the PMG gate (`.github/workflows/pmg.yml`: malware blocking, paranoid mode, two-day cooldown). The gate resolves hash-pinned requirements per test target and downloads the wheels on Linux; test and build jobs install them offline (`--no-index --require-hashes`). Add a new test target in the `plan` job of `pmg.yml`, which is the single source of the CI matrix. `build.yml` builds the wheel and sdist, writes SHA-256 checksums, and, for releases, attests build provenance and a CycloneDX SBOM; the release job verifies those attestations before publishing.

## Architecture

Core packages and modules: `src/dowsedb/core.py` (`Index` public facade), `src/dowsedb/models.py` (`SearchResult`, `Run`, `SentenceEmbedding`), `src/dowsedb/storage/` (`sqlite.py`, `analyzers.py`, `lexical.py`, `vector_store.py`, `tables.py`, `vectors.py`, `indexing.py`), `src/dowsedb/search/` (`precision.py`, `lexical.py`, `queries.py`, `pipeline.py`), `src/dowsedb/vector/` (`parallel.py`, `kernels.py`, `int4.py`, `packed.py`, `hamming.py`, `ivf.py`, `ivf_build.py`, `ivf_search.py`, `matrix.py`), `src/dowsedb/cli.py` (thin argparse wrapper), and `src/dowsedb/__init__.py` (re-exports `Index`, `Run`, `SearchResult`, `SentenceEmbedding`).

### The precision abstraction

Each stored precision has a score field: `hamming_distance` (`binary`), `int4_similarity` (`int4`), `int8_similarity` (`int8`), or `cosine_similarity` (`int16` and `float`). By default, `index_documents()`/`index_queries()` store `binary` and `int16` (`store_int16_embeddings=True`, `store_full_embeddings=False`); `document_embeddings`/`query_embeddings` map to `int16` while `_float`/`_int16`/`_int8`/`_int4`/`_binary` select specific precisions.

`precision=`/`rerank=` normalize through `normalize_precision`/`normalize_rerank`; `rerank=True` is shorthand for `"int16"`.

### Schema

- `documents` — `(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, text_field TEXT NOT NULL DEFAULT 'text', lang_field TEXT NOT NULL DEFAULT 'lang')`, the full row as JSON
- `queries` — `(rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, text_field TEXT NOT NULL DEFAULT 'text')`, the full row as JSON
- `dowse_meta` — `(key TEXT PRIMARY KEY, value TEXT NOT NULL)`, tracking `index_id`, `lexical_version`, `lexical_config`, `vector_version`, and `vector_log_floor` to keep the unified sidecar synchronized with SQLite (no SQLite FTS5 shadow tables)
- `dowse_vector_log` — `(version INTEGER NOT NULL, rowid INTEGER NOT NULL, PRIMARY KEY (version, rowid))`, bounded changelog of document vector rowids powering live in-memory delta overlays over memmapped vector/IVF sidecars
- `dowse_vectors` — `(name TEXT PRIMARY KEY, dim INTEGER NOT NULL)`, recording each vector table's true dimension
- `vec_{documents,queries}_{binary,int4,int8,int16,float}` — created **lazily** by `ensure_vector_table` on first vector of that precision, because the dimension isn't known until then. A table's dim is fixed by whichever call created it.

Vector rows share the payload `rowid` — keep that rowid stable when updating a document or query. Derived search files live under `<db>.dowse/` (or caller-provided `cache_dir=`): `tantivy/` stores `id` (raw, stored), `text` (multilingual folded or configured Snowball/custom analyzer, `stored=False`), `text_cjk` (populated lazily for spaceless CJK/Southeast Asian and Indic scripts), and optional per-language stemmed `text_<lang>` fields; `vectors/` stores immutable versioned `<precision>-v<version>/` memmapped `.npy` / packed-int8 / IVF directories (or in-memory for `:memory:` / readonly fallback).

### Query pipeline

`search()` (one query string) and `batch_search()` (stored query ids → `Run`) are deliberate near-duplicates sharing the same private stages: `_lexical_rank` → `_semantic_rank` → `_rerank_vec` → `_reciprocal_rank_fusion` → `_materialize`. Changes to ranking behavior usually need editing **both** entry points.

Invariants worth preserving:

- Every ranker's score is **higher-is-better** (Tantivy BM25, cosine, and RRF are all higher-is-better).
- Stages pass `(doc_id, extra_dict)` pairs; `_rerank_vec` merges the rerank stage's fields *on top of* the base stage's, so a reranked result carries both stages' fields. `Run._score()` selects `rrf_score` when present and otherwise uses the most recently added recognized score field so eval tools (which read only the TREC SCORE column) always score by the final ranking stage.
- `_batch_query_inputs` / `_query_vectors` prefer a *stored* query embedding over re-encoding the text, so a query searched at `precision="binary"` needs neither a float vector nor a model. This is what makes benchmark reproduction exact.
- Free-form query text goes through script-aware allowlist tokenization (folding diacritics, expanding CJK/Southeast Asian runs into bigram phrases, keeping Indic combining marks intact) rather than a blocklist of query metacharacters; `fuzzy` (`False`/`True`/`0..2`) and `prefix` (`bool`) apply to word fields via Tantivy's `fuzzy_fields`, and `raw=True` opts out for callers writing Tantivy/Lucene query syntax themselves.

### Extension loading

Dense search uses SQLite tables, memmapped `.npy` sidecars with live delta overlays, and Numba; IVF clustering (`>= 4,096` docs) lazily uses `faiss-cpu`'s spherical e-means, and no loadable SQLite extension is required. Stdlib `sqlite3` is the default database driver; `backend="libsql"` (optional extra `[libsql]`) and `conn=` injection are handled through DB-API helpers in `src/dowsedb/storage/sqlite.py`.

### Model plug-in point

`SentenceEmbedding` is just a `encode_documents`/`encode_queries` pair with a lazily-imported `sentence-transformers` model. `Index` never imports it directly — any object with that interface works via `add_model()`. `sentence-transformers` is an optional extra (`[dense]`); keep it out of the import path of anything the base install must run.

### CLI

`cli.py` mirrors the library API as `index` / `search` / `batch-search` / `auto`. Every option is settable via flag or `DOWSEDB_*` env var (flag wins), because the Docker image is configured with `docker run -e`. `auto` is the image's default `CMD`: it indexes whatever JSONL files exist under `/data`, then batch-searches stored queries or answers `DOWSEDB_QUERY`. New options should follow the flag-plus-env-var pattern and be reflected in the Docker section of `README.md` and `cli.py`'s module docstring.

## Conventions

- Public API surface is documented in `core.py`'s module docstring and mirrored in `README.md` — when the `mode`/`precision`/`rerank` vocabulary changes, update both.
- Comments in this codebase explain *why* (the rowid/upsert coupling, the score-field priority, int8 normalization). Match that: explain the constraint, not the syntax.
- `SearchResult` is a `Mapping` with attribute access; `Run` is a `dict` subclass. Both are intentionally thin so results drop straight into pandas/JSON.
