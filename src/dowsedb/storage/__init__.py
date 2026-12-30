"""SQLite/libSQL persistence, table views, analyzers, Tantivy, and vector sidecars.

This subpackage manages SQLite and `libsql` schemas, transaction savepoints,
read-only collection views, batch ingestion, multilingual Tantivy analyzers,
deferred Tantivy commits, and versioned memory-mapped vector sidecars.

## Modules

- `dowsedb.storage.sqlite`: Database connections (`sqlite` and `libsql`),
  WAL setup, savepoints, schema creation, version counters, and rowid lookups.
- `dowsedb.storage.tables`: Read-only `PayloadTable` and `EmbeddingTable`
  mapping views and input row normalization (`rows_from`, `index_records`).
- `dowsedb.storage.indexing`: Atomic batch ingestion (`index_rows`), Tantivy
  compaction (`optimize_fts`), and metadata patching (`update_metadata`).
- `dowsedb.storage.analyzers`: Multilingual script folding, Snowball stemmer
  routing, `LexicalConfig`, Tantivy schema creation, and custom tokenizer hooks.
- `dowsedb.storage.lexical`: `TantivyStore` lifecycle, writer serialization,
  buffered commits, bulk streaming, and read-only in-memory fallback.
- `dowsedb.storage.vectors`: Vector metadata table helpers, batch validation,
  and precision BLOB encoders.
- `dowsedb.storage.vector_store`: `VectorStore` and `DeltaMatrix` for versioned
  memory-mapped `.npy`/IVF sidecars with live in-memory delta overlays.
"""
