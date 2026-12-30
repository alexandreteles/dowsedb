"""Public result containers and pluggable retrieval model adapters."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np


class SearchResult(Mapping):
    """One ranked hit.

    Supports both attribute access (``r.id``, ``r.document``) and
    dict-like access (``r["id"]``, ``r.get("cosine_similarity")``,
    ``dict(r)``), so results drop straight into pandas/JSON without a
    conversion step.
    """

    __slots__ = ("_data",)

    def __init__(self, **fields: Any):
        object.__setattr__(self, "_data", fields)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __reversed__(self) -> Iterator[str]:
        return reversed(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"SearchResult({self._data!r})"


class Run(dict):
    """Batch-search output: ``{query_id: [SearchResult, ...]}``.

    A thin ``dict`` subclass carrying its own evaluation-oriented
    conveniences, so batch results are self-contained instead of needing a
    separate free function that has to guess their shape.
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
        """Write this run to *path* in the standard 6-column TREC format:
        ``QID Q0 DOCID RANK SCORE TAG``."""
        output_path = Path(path)
        with output_path.open("w", encoding="utf-8") as handle:
            for query_id, results in self.items():
                rows = results[:top_k] if top_k is not None else results
                row_count = len(rows)
                for rank, result in enumerate(rows, start=1):
                    score = self._score(result, rank, row_count)
                    handle.write(f"{query_id} Q0 {result['id']} {rank} {score} {tag}\n")

    def to_dataframe(self):
        """Flatten this run into a ``pandas.DataFrame`` with one row per
        (query, result) pair — handy for ``sklearn``/``pytrec_eval``-style
        analysis. Requires ``pandas``."""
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
    """Dense-retrieval model backed by a ``sentence-transformers`` model.

    Pass an instance to :meth:`Index.add_model` to enable
    ``mode="semantic"``/``mode="hybrid"`` search and on-the-fly embedding
    during :meth:`Index.index_documents`/:meth:`Index.index_queries`.

    This is the extension point for future retrieval families: a
    ``ColbertModel`` or ``SpladeModel`` would implement the same
    ``encode_documents``/``encode_queries`` interface and drop in via
    ``add_model()`` without any change to ``Index``.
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
        model_kwargs: dict | None = None,
        batch_size: int | None = None,
        max_seq_length: int | None = None,
    ):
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
        self._model = None  # lazily loaded

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                self._model_name, truncate_dim=self._truncate_dim, **self._load_options
            )
            if self._max_seq_length is not None:
                model.max_seq_length = self._max_seq_length
            self._model = model
        return self._model

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(list(texts), **self._encode_options), dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        prompted = [self._query_prompt.format(query=text) for text in texts]
        return np.asarray(self.model.encode(prompted, **self._encode_options), dtype=np.float32)
