"""Public result containers and pluggable retrieval model adapters.

This module defines the data types returned by search calls (`SearchResult`
and `Run`) and the default dense retrieval adapter (`SentenceEmbedding`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from sentence_transformers import SentenceTransformer


class SearchResult(Mapping[str, Any]):
    """One ranked search hit with attribute and mapping access.

    Read fields as attributes (`result.id`, `result.document`) or as mapping
    items (`result["id"]`, `result.get("cosine_similarity")`, `dict(result)`).

    Common fields include:
        - `id` (`str`): External document ID.
        - `document` (`dict[str, Any]`): Stored document payload, omitted when
          `include_documents=False`.
        - `score` (`float`): Tantivy BM25 score for lexical search.
        - `hamming_distance` (`int`): Binary Hamming distance (smaller is better).
        - `int4_similarity` (`float`): Int4 cosine similarity.
        - `int8_similarity` (`float`): Int8 cosine similarity.
        - `cosine_similarity` (`float`): Int16 or float32 cosine similarity.
        - `rrf_score` (`float`): Reciprocal rank fusion score for hybrid search.
        - `lexical_rank` (`int | None`): 1-based lexical rank in hybrid search.
        - `semantic_rank` (`int | None`): 1-based semantic rank in hybrid search.
        - `snippet` (`str`): Highlighted text fragment from `Index.snippet`.
        - `highlight` (`str`): Highlighted full text from `Index.highlight`.
    """

    __slots__ = ("_data",)

    def __init__(self, **fields: Any) -> None:
        """Create a search hit from keyword fields.

        Args:
            **fields (Any): Key-value fields to store in the result.
        """
        object.__setattr__(self, "_data", fields)

    def __getattr__(self, name: str) -> Any:
        """Return a stored field by attribute name.

        Args:
            name (str): Field name to look up.

        Returns:
            Any: Stored value for `name`.

        Raises:
            AttributeError: If `name` is not present in the result.
        """
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __getitem__(self, key: str) -> Any:
        """Return a stored field by key.

        Args:
            key (str): Field name to look up.

        Returns:
            Any: Stored value for `key`.

        Raises:
            KeyError: If `key` is not present in the result.
        """
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        """Yield stored field names in insertion order.

        Returns:
            Iterator[str]: Iterator over field names.
        """
        return iter(self._data)

    def __reversed__(self) -> Iterator[str]:
        """Yield stored field names in reverse insertion order.

        Returns:
            Iterator[str]: Reverse iterator over field names.
        """
        return reversed(self._data)

    def __len__(self) -> int:
        """Return the number of stored fields.

        Returns:
            int: Field count.
        """
        return len(self._data)

    def __repr__(self) -> str:
        """Return a readable representation of the result.

        Returns:
            str: String representation of this `SearchResult`.
        """
        return f"SearchResult({self._data!r})"


class Run(dict[str, list[SearchResult]]):
    """Batch-search output mapping `{query_id: [SearchResult, ...]}`.

    This `dict` subclass adds evaluation helpers (`write_trec` and
    `to_dataframe`) directly to batch search results.
    """

    # Recognized score fields and whether lower-is-better (must be negated
    # for the TREC SCORE column). Hybrid fusion always ranks by rrf_score;
    # otherwise the most recently added stage score wins (preserving rerank
    # order in any direction, e.g. float -> binary as well as binary -> float).
    _SCORE_NEGATE: ClassVar[dict[str, bool]] = {
        "cosine_similarity": False,
        "int8_similarity": False,
        "int4_similarity": False,
        "hamming_distance": True,
        "score": False,
    }

    def write_trec(
        self,
        path: str | Path,
        tag: str = "run",
        top_k: int | None = None,
    ) -> None:
        """Write this run in standard 6-column TREC format.

        Each line has the format `QID Q0 DOCID RANK SCORE TAG`. The score uses
        `rrf_score` when present; otherwise it uses the last recognized score
        field and negates `hamming_distance` so larger scores rank higher.

        Args:
            path (str | Path): Output file path.
            tag (str): Run tag written to column 6.
            top_k (int | None): Optional maximum number of hits per query.

        Raises:
            OSError: If the output file cannot be opened or written.
        """
        output_path = Path(path)
        with output_path.open("w", encoding="utf-8") as handle:
            for query_id, results in self.items():
                rows = results[:top_k] if top_k is not None else results
                row_count = len(rows)
                for rank, result in enumerate(rows, start=1):
                    score = self._score(result, rank, row_count)
                    handle.write(f"{query_id} Q0 {result['id']} {rank} {score} {tag}\n")

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten this run into a `pandas.DataFrame`.

        Each row represents one `(query_id, rank, ...result)` entry.

        Returns:
            pandas.DataFrame: Flattened run table for evaluation workflows.

        Raises:
            ImportError: If the optional `pandas` package (`dowsedb[eval]`) is
                not installed.
        """
        import pandas as pd

        rows = []
        for query_id, results in self.items():
            for rank, result in enumerate(results, start=1):
                rows.append({"query_id": query_id, "rank": rank, **result})
        return pd.DataFrame(rows)

    @classmethod
    def _score(cls, result: SearchResult, fallback_rank: int, fallback_size: int) -> float:
        rrf = result.get("rrf_score")
        if rrf is not None:
            return rrf
        for field in reversed(tuple(result)):
            negate = cls._SCORE_NEGATE.get(field)
            if negate is not None and result[field] is not None:
                return -result[field] if negate else result[field]
        # No recognized score field — synthesize one that preserves the
        # existing (best-first) ordering.
        return float(fallback_size - fallback_rank + 1)


class SentenceEmbedding:
    """Dense embedding model backed by `sentence-transformers`.

    Pass an instance to `Index.add_model` to allow semantic and hybrid search
    and on-the-fly encoding during `Index.index_documents` and
    `Index.index_queries`. Custom embedding models can implement the same
    `encode_documents` and `encode_queries` methods.
    """

    def __init__(
        self,
        model_name: str = "mixedbread-ai/mxbai-embed-large-v1",
        truncate_dim: int | None = 512,
        query_prompt: str = "Represent this query for searching relevant documents: {query}",
        *,
        device: str | None = None,
        backend: str | None = None,
        revision: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
        batch_size: int | None = None,
        max_seq_length: int | None = None,
    ) -> None:
        """Configure a lazily loaded `SentenceTransformer` encoder.

        Args:
            model_name (str): Hugging Face model ID or local model path.
            truncate_dim (int | None): Optional Matryoshka output vector size.
            query_prompt (str): Format string applied to each query via
                `query_prompt.format(query=text)`.
            device (str | None): Target inference device (for example `"cpu"`
                or `"cuda"`).
            backend (str | None): Optional Sentence Transformers backend name.
            revision (str | None): Optional model revision or commit hash.
            model_kwargs (dict[str, Any] | None): Extra keyword arguments
                forwarded to `SentenceTransformer`.
            batch_size (int | None): Positive encoder batch size.
            max_seq_length (int | None): Positive input token limit.

        Raises:
            ValueError: If `batch_size` or `max_seq_length` is less than 1.
        """
        if batch_size is not None and batch_size < 1:
            raise ValueError("Encoder batch_size must be positive")
        if max_seq_length is not None and max_seq_length < 1:
            raise ValueError("max_seq_length must be positive")
        options = {
            "device": device,
            "backend": backend,
            "revision": revision,
            "model_kwargs": model_kwargs,
        }
        self._load_options = {key: value for key, value in options.items() if value is not None}
        self._encode_options = {} if batch_size is None else {"batch_size": batch_size}
        self._max_seq_length = max_seq_length
        self._model_name = model_name
        self._truncate_dim = truncate_dim
        self._query_prompt = query_prompt
        self._model: SentenceTransformer | None = None  # lazily loaded

    @property
    def model(self) -> SentenceTransformer:
        """Return the underlying `SentenceTransformer`, loading it on first use.

        Returns:
            sentence_transformers.SentenceTransformer: Loaded model instance.

        Raises:
            ImportError: If `sentence-transformers` (`dowsedb[dense]`) is not
                installed.
        """
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self._model_name, truncate_dim=self._truncate_dim, **self._load_options
            )
            if self._max_seq_length is not None:
                model.max_seq_length = self._max_seq_length
            self._model = model
        return self._model

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode document texts into float32 vectors.

        Args:
            texts (Sequence[str]): Document strings to encode.

        Returns:
            numpy.ndarray: Float32 array with shape `(len(texts), dim)`.

        Raises:
            ImportError: If `sentence-transformers` is not installed.
        """
        return np.asarray(self.model.encode(list(texts), **self._encode_options), dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Encode query texts with `query_prompt` into float32 vectors.

        Args:
            texts (Sequence[str]): Query strings to encode.

        Returns:
            numpy.ndarray: Float32 array with shape `(len(texts), dim)`.

        Raises:
            ImportError: If `sentence-transformers` is not installed.
            KeyError: If `query_prompt` references an unknown format key.
            ValueError: If `query_prompt` contains invalid format syntax.
        """
        prompted = [self._query_prompt.format(query=text) for text in texts]
        return np.asarray(self.model.encode(prompted, **self._encode_options), dtype=np.float32)
