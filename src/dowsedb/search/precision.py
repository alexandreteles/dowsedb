"""Vector precision constants, option validation, and score conversions.

This module defines the supported vector precisions, their score field names
and NumPy dtypes, and validators shared by interactive and batch search.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

import numpy as np

PRECISIONS: tuple[str, ...] = ("binary", "int4", "int8", "int16", "float")
"""Canonical vector precision names supported for storage and search."""

SCORE_FIELD: dict[str, str] = {
    "binary": "hamming_distance",
    "int4": "int4_similarity",
    "int8": "int8_similarity",
    "int16": "cosine_similarity",
    "float": "cosine_similarity",
}
"""Mapping from precision name to the score key written on `SearchResult`."""

NUMPY_DTYPE: dict[str, Any] = {
    "binary": np.uint8,
    "int4": np.uint8,
    "int8": np.int8,
    "int16": np.int16,
    "float": np.float32,
}
"""Mapping from precision name to the NumPy dtype used to decode stored BLOBs."""

POPCOUNT_U8: np.ndarray = np.array([byte.bit_count() for byte in range(256)], dtype=np.uint8)
"""Lookup table mapping each byte value (`0..255`) to its set-bit count."""


def normalize_precision(value: str) -> str:
    """Validate and return a canonical precision name.

    Args:
        value (str): Precision name to check.

    Returns:
        str: Validated precision name from `PRECISIONS`.

    Raises:
        ValueError: If `value` is not in `PRECISIONS`.
    """
    if value not in PRECISIONS:
        raise ValueError(
            f"Invalid precision {value!r}; expected 'binary', 'int4', 'int8', 'int16', or 'float'."
        )
    return value


def normalize_rerank(rerank: bool | str | None) -> str | None:
    """Normalize a `rerank` option into `None` or a canonical precision name.

    `True` selects `"int16"`. `False` and `None` disable reranking.

    Args:
        rerank (bool | str | None): Rerank flag or precision name.

    Returns:
        str | None: Canonical precision name, or `None` when disabled.

    Raises:
        ValueError: If a string `rerank` value is not in `PRECISIONS`.
    """
    if rerank is False or rerank is None:
        return None
    if rerank is True:
        return "int16"
    return normalize_precision(rerank)


def validate_nprobe(nprobe: int | None) -> int | None:
    """Validate an optional IVF cluster probe count.

    Args:
        nprobe (int | None): Positive integer probe count, or `None` for exact
            search.

    Returns:
        int | None: Validated probe count or `None`.

    Raises:
        ValueError: If `nprobe` is a `bool`, not an `int`, or less than 1.
    """
    if nprobe is None:
        return None
    if isinstance(nprobe, bool) or not isinstance(nprobe, int) or nprobe < 1:
        raise ValueError("nprobe must be a positive integer")
    return nprobe


def supplied_query_vectors(value: Any, mode: str, rerank: str | None) -> dict[str, bytes] | None:
    """Validate a caller-supplied query vector and pack it as a float32 BLOB.

    Args:
        value (Any): 1-D finite sequence or array of floats, or `None`.
        mode (str): Requested search mode.
        rerank (str | None): Normalized rerank precision, or `None`.

    Returns:
        dict[str, bytes] | None: `{"float": blob}` when `value` is given, or
            `None`.

    Raises:
        ValueError: If `value` is supplied for lexical search without rerank,
            or if `value` is not a nonempty, finite, 1-D vector.
    """
    if value is None:
        return None
    if mode == "lexical" and not rerank:
        raise ValueError("query_embedding requires semantic search, hybrid search, or reranking")
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("query_embedding must be a nonempty, finite, one-dimensional vector")
    return {"float": vector.tobytes()}


def valid_distance(precision: str, value: Any) -> bool:
    """Return `True` when `value` is a valid score for `precision`.

    Args:
        precision (str): Canonical vector precision name.
        value (Any): Computed distance or similarity score.

    Returns:
        bool: `True` when `value` is not `None` and is finite for cosine
            precisions.
    """
    return value is not None and (precision == "binary" or isfinite(value))


def score_value(precision: str, value: Any) -> int | float:
    """Convert a raw score to `int` for `"binary"` or `float` otherwise.

    Args:
        precision (str): Canonical vector precision name.
        value (Any): Raw numeric score.

    Returns:
        int | float: Python `int` for Hamming distance or `float` for cosine
            similarity.
    """
    return int(value) if precision == "binary" else float(value)
