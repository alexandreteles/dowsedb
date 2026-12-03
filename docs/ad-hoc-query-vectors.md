# Externally encoded interactive queries

Pass a query vector to `Index.search(..., query_embedding=vector)` when the
application already has the embedding. Use the model, revision, and query
prompt appropriate for the document embeddings.

ScryDB converts a finite, one-dimensional input to float32. It uses this
vector for the first dense stage and for reranking. Quantization and distance
calculations follow the same path as a freshly encoded query. The attached
model is used only when the caller omits the vector.

For vector-only semantic search, pass an empty string for the text. Hybrid
search and lexical reranking use the text for FTS5. A lexical request with
a vector and no reranking raises `ValueError`. Interactive search reads the
index without adding a row to the query table.
