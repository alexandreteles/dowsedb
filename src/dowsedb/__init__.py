"""Lexical, semantic, and hybrid search built on SQLite and Tantivy.

`dowsedb` stores documents, queries, and vector embeddings in SQLite (or
opt-in `libsql`) as the single source of truth. A rebuildable local sidecar
directory (`<db>.dowse/` or `cache_dir`) stores the Tantivy full-text index
and memory-mapped vector and IVF files.

## Entry points

- `Index` (`dowsedb.core.Index`): Open a database, attach an embedding model,
  index documents and queries, update metadata, compact sidecars, and run
  lexical, semantic, hybrid, snippet, or highlight queries.
- `SentenceEmbedding` (`dowsedb.models.SentenceEmbedding`): Encode documents
  and queries with a `sentence-transformers` model.
- `SearchResult` (`dowsedb.models.SearchResult`): Read one ranked search hit
  by attribute or mapping key.
- `Run` (`dowsedb.models.Run`): Store batch search results and export them
  to TREC format or a `pandas.DataFrame`.
- `dowsedb.cli`: Run indexing, optimization, ad-hoc search, batch search, or
  the environment-driven `auto` pipeline from the command line.

## Subpackages

- `dowsedb.search`: Query validation, Tantivy ranking, snippet and highlight
  markup, vector query resolution, and search orchestration.
- `dowsedb.storage`: SQLite and libSQL connections, schema management, table
  views, batch indexing, multilingual analyzers, Tantivy storage, and vector
  sidecar persistence.
- `dowsedb.vector`: Numba SIMD, Hamming, int4, cosine, and spherical e-means
  IVF search kernels.

## Quick start

```python
from dowsedb import Index, SentenceEmbedding

with Index.open("idx.db") as index:
    index.add_model(SentenceEmbedding())
    index.index_documents("corpus.jsonl", id_field="docid", text_field="text")
    results = index.search("some query", mode="hybrid", rerank=True)
```
"""

from .core import Index
from .models import Run, SearchResult, SentenceEmbedding

__all__ = ["Index", "Run", "SearchResult", "SentenceEmbedding"]

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _version

    __version__ = _version("dowsedb")
except PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "0.0.0"
