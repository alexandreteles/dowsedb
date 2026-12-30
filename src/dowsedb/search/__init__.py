"""Lexical, semantic, hybrid, and batch search pipeline.

This subpackage implements query validation, Tantivy BM25 ranking, snippet and
highlight generation, Reciprocal Rank Fusion (RRF), query vector resolution,
and streaming fallback scoring for uncommitted transactions.

## Modules

- `dowsedb.search.pipeline`: High-level `search_one` and `batch_search`
  orchestration across lexical, semantic, and hybrid modes.
- `dowsedb.search.lexical`: Tantivy query building, BM25 ranking, UTF-8-safe
  snippet and highlight rendering, RRF fusion, and `SearchResult`
  materialization.
- `dowsedb.search.precision`: Precision constants (`PRECISIONS`, `SCORE_FIELD`,
  `NUMPY_DTYPE`, `POPCOUNT_U8`), option validators, and score converters.
- `dowsedb.search.queries`: Stored and on-the-fly query vector resolution and
  streaming SQLite fallback scoring.
"""
