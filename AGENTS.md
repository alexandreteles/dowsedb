# dowsedb

dowsedb is a Python library and command-line tool for lexical, semantic, and hybrid search.
Use ASD-STE100 Simplified Technical English for replies, comments, and documentation.

## Development

Run commands from the repository root. `.python-version` selects Python 3.15.
The package supports Python 3.11 and later.

| Task | Command |
| --- | --- |
| Create the development environment | `uv venv && uv pip install -e ".[eval,test]"` |
| Show CLI options | `uv run --no-project --python .venv dowsedb --help` |
| Run tests on request | `uv run --no-project --python .venv pytest -q` |
| Build and check distributions | `uv build && uvx twine check --strict dist/*` |
| Build the Docker image | `docker build -t dowsedb .` |

- Add, change, or run tests only when the user asks.
- The `all` extra includes only `dense` and `eval`. Select `test` and `libsql` separately.
- Import optional packages only in features that need them.

## Public interface

- Start with `Index` in `src/dowsedb/core.py`. Keep docstrings, package exports, and `README.md` consistent.
- Give each new CLI option a `DOWSEDB_*` variable in `cli.py`. Flags take priority.
- Update the Docker section of `README.md` when CLI options change. Docker runs `dowsedb auto` in `/data`.
- Implement `encode_documents()` and `encode_queries()` for each embedding model.

## Database writes

SQLite or libSQL stores the documents, queries, and embeddings.

- Preserve each `rowid`. It links the document or query to its vectors.
- Use `savepoint(conn, immediate=True)` from `storage/sqlite.py`. It uses `BEGIN IMMEDIATE` for top-level writes and savepoints for nested writes.
- Never commit a caller's transaction or close a caller's connection.
- In `storage/indexing.py`, update rows, versions, and the vector log in one transaction per batch.
- Use `Index.batch()` to group writes. On rollback, discard the related Tantivy updates.
- Use `update_metadata()` only for fields that do not affect indexing.

## Search cache

dowsedb can rebuild `tantivy/` and `vectors/` in `<db>.dowse/` or `cache_dir` from the database.

- Publish cache changes only after commit. For uncommitted changes, use Tantivy in memory and read vectors from the database.
- Rebuild the index from the database if the change log is incomplete.
- For read-only connections, rebuild missing or outdated indexes in memory.
- Serialize Tantivy writers per directory. Release memory maps before you replace files on Windows.
- Keep `flush()`, `optimize()`, `optimize_fts()`, and `sync()` outside active transactions.
- Use `dowsedb optimize` to compact both indexes.

## Search results

- Keep validation and ranking consistent across `search_one()` and `batch_search()` in `search/pipeline.py`.
- Use compatible stored query vectors before you call a model. The default storage formats are binary and int16. `rerank=True` selects int16.
- Keep vector search exact by default. Use `nprobe` to limit IVF clusters for int16 or float search.
- Rank smaller Hamming distances first. Rank larger similarities and BM25 scores first. Break ties by document ID.
- Preserve score fields during reranking. Hybrid search combines lexical and semantic ranks with reciprocal rank fusion.
- For TREC output, `Run._score()` uses `rrf_score` if available. Otherwise, it uses the last recognized score. It negates Hamming distance.
- Interpret Tantivy query syntax only with `raw=True`. Preserve UTF-8 byte offsets for snippets and highlighting.

## CI and releases

- Set test targets in the `plan` job in `.github/workflows/pmg.yml`. CI checks dependency hashes and tests the installed package.
- Use Conventional Commits. Let semantic-release update `pyproject.toml`, create the tag, and publish the GitHub release from `main`.
