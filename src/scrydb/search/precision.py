"""Vector precision constants, option validation, and score conversions."""
from __future__ import annotations

from math import isfinite

import numpy as np

# The vector representations an embedding can be stored and searched in.
PRECISIONS = ("binary", "int4", "int8", "int16", "float")

# Legacy/ergonomic spellings from the Hamming-distance-based v0.1.x API,
# kept working as aliases: "hamming" was always binary/ubinary search,
# "cosine" was always full-precision.
PRECISION_ALIASES = {"hamming": "binary", "cosine": "float"}

# The result field each precision's base or rerank ranking is reported under.
SCORE_FIELD = {
    "binary": "hamming_distance",
    "int4": "int4_similarity",
    "int8": "int8_similarity",
    "int16": "cosine_similarity",
    "float": "cosine_similarity",
}

# NumPy dtype used to decode a precision's stored embedding blob back into an array.
NUMPY_DTYPE = {
    "binary": np.uint8,
    "int4": np.uint8,
    "int8": np.int8,
    "int16": np.int16,
    "float": np.float32,
}
POPCOUNT_U8 = np.array([bin(byte).count("1") for byte in range(256)], dtype=np.uint8)


def normalize_precision(value: str) -> str:
    """Resolve a precision name or legacy alias to a canonical precision."""
    resolved = PRECISION_ALIASES.get(value, value)
    if resolved not in PRECISIONS:
        raise ValueError(
            f"Invalid precision {resolved!r}; expected 'binary', 'int4', 'int8', 'int16', or 'float' "
            "(legacy aliases 'hamming'/'cosine' are also accepted)."
        )
    return resolved


def normalize_rerank(rerank: "bool | str | None", default_precision: str = "int16") -> "str | None":
    """Normalize the public ``rerank=`` argument to ``None`` or a canonical precision.

    ``True`` selects *default_precision* (``"int16"`` by default, or ``"float"``
    when falling back on float-only indexes).
    """
    if rerank is False or rerank is None:
        return None
    if rerank is True:
        return default_precision
    return normalize_precision(rerank)


def validate_nprobe(nprobe: "int | None") -> "int | None":
    if nprobe is None:
        return None
    if isinstance(nprobe, bool) or not isinstance(nprobe, int) or nprobe < 1:
        raise ValueError("nprobe must be a positive integer")
    return nprobe


def supplied_query_vectors(value, mode: str, rerank: "str | None") -> "dict[str, bytes] | None":
    if value is None:
        return None
    if mode == "lexical" and not rerank:
        raise ValueError("query_embedding requires semantic search, hybrid search, or reranking")
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("query_embedding must be a nonempty, finite, one-dimensional vector")
    return {"float": vector.tobytes()}


def valid_distance(precision: str, value) -> bool:
    return value is not None and (precision == "binary" or isfinite(value))


def score_value(precision: str, value):
    return int(value) if precision == "binary" else float(value)
