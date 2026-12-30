"""Exact cosine, scalar quantization, norm, and thread-safe heap kernels.

This module provides Numba-compiled kernels for cosine similarity, scaled dot
products, symmetric `int8`/`int16` quantization, L2 row norms, and deterministic
top-`k` heap selection, plus re-exports of core Hamming, packed, and parallel
helpers.
"""

from __future__ import annotations

import heapq

import numpy as np
from numba import njit, prange

from .hamming import hamming_batch as _hamming_batch_impl
from .hamming import hamming_selected
from .hamming import hamming_topk as _hamming_topk_impl
from .packed import PACKED_ROWS, packed_scores
from .parallel import available_cores, parallel_enabled

__all__ = [
    "PACKED_ROWS",
    "available_cores",
    "cosine_similarities",
    "dot_rows_scaled",
    "exact_topk_into",
    "hamming_batch",
    "hamming_selected",
    "hamming_topk",
    "packed_scores",
    "parallel_enabled",
    "push_top_float32",
    "quantize_int8",
    "quantize_int8_batch",
    "quantize_int16",
    "quantize_int16_batch",
    "row_norms",
    "winners",
]

_PAR_DOT_OPS = 2_000_000
_PAR_NORM_OPS = 2_000_000
_PAR_QUANT_OPS = 250_000


@njit(cache=True, fastmath={"reassoc", "contract"})
def _dot_rows_scaled_serial(rows, inverse_norms, query):
    row_count = len(rows)
    dimension_count = len(query)
    scores = np.empty(row_count, dtype=np.float32)
    for row_index in range(row_count):
        scale = inverse_norms[row_index]
        if scale == 0.0:
            scores[row_index] = np.float32(-np.inf)
            continue
        dot = np.float32(0.0)
        for dim in range(dimension_count):
            dot += np.float32(rows[row_index, dim]) * query[dim]
        scores[row_index] = dot * scale
    return scores


@njit(cache=True, fastmath={"reassoc", "contract"}, parallel=True)
def _dot_rows_scaled_parallel(rows, inverse_norms, query):
    row_count = len(rows)
    dimension_count = len(query)
    scores = np.empty(row_count, dtype=np.float32)
    for row_index in prange(row_count):
        scale = inverse_norms[row_index]
        if scale == 0.0:
            scores[row_index] = np.float32(-np.inf)
            continue
        dot = np.float32(0.0)
        for dim in range(dimension_count):
            dot += np.float32(rows[row_index, dim]) * query[dim]
        scores[row_index] = dot * scale
    return scores


def dot_rows_scaled(rows: np.ndarray, inverse_norms: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Compute `float32` scaled dot products across all rows.

    Args:
        rows (numpy.ndarray): 2-D numeric matrix of shape `(N, dim)`.
        inverse_norms (numpy.ndarray): 1-D `float32` reciprocal row norms (`0.0`
            for zero rows).
        query (numpy.ndarray): 1-D `float32` unit query vector of length `dim`.

    Returns:
        numpy.ndarray: 1-D `float32` approximate cosine scores (`-inf` for zero
            rows).
    """
    if parallel_enabled(len(rows) * len(query), _PAR_DOT_OPS):
        return _dot_rows_scaled_parallel(rows, inverse_norms, query)
    return _dot_rows_scaled_serial(rows, inverse_norms, query)


@njit(inline="always")
def _cosine_similarity_row(rows, norms, query, query_norm, row_index):
    denominator = norms[row_index] * query_norm
    if denominator <= 0.0 or not np.isfinite(denominator):
        return -np.inf
    dot = 0.0
    for dim in range(len(query)):
        dot += np.float64(rows[row_index, dim]) * query[dim]
    return max(-1.0, min(1.0, dot / denominator))


@njit(cache=True)
def cosine_similarities(
    rows: np.ndarray,
    norms: np.ndarray,
    query: np.ndarray,
    query_norm: float,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact `float64` cosine similarities for all rows or `positions`.

    Args:
        rows (numpy.ndarray): 2-D numeric matrix of shape `(N, dim)`.
        norms (numpy.ndarray): 1-D `float64` L2 row norms of length `N`.
        query (numpy.ndarray): 1-D `float64` query vector of length `dim`.
        query_norm (float): L2 norm of `query`.
        positions (numpy.ndarray | None): Optional 1-D row indices to score.
            When `None`, scores all `N` rows.

    Returns:
        numpy.ndarray: 1-D `float64` cosine similarities clamped to `[-1, 1]`,
            or `-inf` when a norm is non-positive or non-finite.
    """
    count = len(rows) if positions is None else len(positions)
    scores = np.full(count, -np.inf, dtype=np.float64)
    if query_norm <= 0.0 or not np.isfinite(query_norm):
        return scores
    for index in range(count):
        row_index = index if positions is None else positions[index]
        scores[index] = _cosine_similarity_row(rows, norms, query, query_norm, row_index)
    return scores


@njit(cache=True)
def winners(scores: np.ndarray, limit: int) -> np.ndarray:
    """Return indices of the `limit` highest scores, breaking ties by smaller index.

    Args:
        scores (numpy.ndarray): 1-D numeric score array.
        limit (int): Maximum number of winning indices to return.

    Returns:
        numpy.ndarray: 1-D `intp` indices ordered by descending score, then
            ascending index.
    """
    count = len(scores)
    if limit <= 0 or count == 0:
        return np.empty(0, dtype=np.intp)
    if limit > count:
        limit = count
    heap = [(scores[index], -index) for index in range(limit)]
    heapq.heapify(heap)
    for index in range(limit, count):
        if scores[index] > heap[0][0]:
            heapq.heapreplace(heap, (scores[index], -index))
    heap.sort(reverse=True)
    return np.array([-position for _, position in heap], dtype=np.intp)


def hamming_topk(rows: np.ndarray, query: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact top-`limit` row positions and smallest Hamming distances.

    Args:
        rows (numpy.ndarray): 2-D `uint64` matrix of shape `(N, words)`.
        query (numpy.ndarray): 1-D `uint64` query vector of length `words`.
        limit (int): Maximum number of hits to return.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: `(positions, distances)` arrays
            with dtypes `intp` and `int32`.
    """
    return _hamming_topk_impl(rows, query, limit, winners)


def hamming_batch(
    rows: np.ndarray, queries: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact top-`limit` Hamming hits for a batch of binary queries.

    Args:
        rows (numpy.ndarray): 2-D `uint64` matrix of shape `(N, words)`.
        queries (numpy.ndarray): 2-D `uint64` query matrix of shape `(Q, words)`.
        limit (int): Maximum number of hits per query.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: `(positions, distances)` arrays
            with shape `(Q, min(limit, N))` and dtypes `intp` and `int32`.
    """
    return _hamming_batch_impl(rows, queries, limit, winners)


# ---------------------------------------------------------------------------
# Array-backed binary heaps (safe inside Numba prange without Python lists)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _sift_min_float32(scores, positions, heap_size, root):
    while True:
        left = 2 * root + 1
        if left >= heap_size:
            break
        smallest = left
        right = left + 1
        if right < heap_size and scores[right] < scores[left]:
            smallest = right
        if scores[smallest] < scores[root]:
            scores[root], scores[smallest] = scores[smallest], scores[root]
            positions[root], positions[smallest] = positions[smallest], positions[root]
            root = smallest
        else:
            break


@njit(cache=True)
def push_top_float32(
    best_scores: np.ndarray,
    best_positions: np.ndarray,
    filled: int,
    limit: int,
    score: np.float32,
    position: int,
) -> int:
    """Push `(score, position)` into a bounded min-heap of the `limit` largest scores.

    Args:
        best_scores (numpy.ndarray): Heap score buffer of length `limit` (`float32`).
        best_positions (numpy.ndarray): Heap position buffer of length `limit` (`int32`).
        filled (int): Current number of entries stored in the heap.
        limit (int): Maximum heap capacity.
        score (numpy.float32): Candidate score.
        position (int): Candidate row position.

    Returns:
        int: Updated count of filled heap entries (`<= limit`).
    """
    if filled < limit:
        best_scores[filled] = score
        best_positions[filled] = position
        filled += 1
        if filled == limit:
            for index in range(limit // 2 - 1, -1, -1):
                _sift_min_float32(best_scores, best_positions, limit, index)
    elif score > best_scores[0]:
        best_scores[0] = score
        best_positions[0] = position
        _sift_min_float32(best_scores, best_positions, limit, 0)
    return filled


@njit(cache=True)
def _sift_min_float64(scores, positions, heap_size, root):
    """Min-heap on (score, -position) so the lowest score or largest position sits at root."""
    while True:
        left = 2 * root + 1
        if left >= heap_size:
            break
        worst = left
        right = left + 1
        if right < heap_size and (
            scores[right] < scores[left]
            or (scores[right] == scores[left] and positions[right] > positions[left])
        ):
            worst = right
        if scores[worst] < scores[root] or (
            scores[worst] == scores[root] and positions[worst] > positions[root]
        ):
            scores[root], scores[worst] = scores[worst], scores[root]
            positions[root], positions[worst] = positions[worst], positions[root]
            root = worst
        else:
            break


@njit(cache=True)
def _heapsort_descending_float64(scores, positions, count):
    for end in range(count - 1, 0, -1):
        scores[0], scores[end] = scores[end], scores[0]
        positions[0], positions[end] = positions[end], positions[0]
        _sift_min_float64(scores, positions, end, 0)


@njit(cache=True)
def exact_topk_into(
    rows: np.ndarray,
    norms: np.ndarray,
    query: np.ndarray,
    query_norm: float,
    candidates: np.ndarray,
    limit: int,
    out_positions: np.ndarray,
    out_scores: np.ndarray,
) -> int:
    """Score `candidates` in exact `float64` cosine and write top-`limit` descending.

    Breaks score ties by smaller row position.

    Args:
        rows (numpy.ndarray): 2-D numeric matrix of shape `(N, dim)`.
        norms (numpy.ndarray): 1-D `float64` L2 row norms.
        query (numpy.ndarray): 1-D `float64` query vector.
        query_norm (float): L2 norm of `query`.
        candidates (numpy.ndarray): 1-D array of candidate row indices.
        limit (int): Maximum number of hits to retain.
        out_positions (numpy.ndarray): Pre-allocated `int32` output buffer of
            length `>= limit`.
        out_scores (numpy.ndarray): Pre-allocated `float64` output buffer of
            length `>= limit`.

    Returns:
        int: Number of valid hits written to `out_positions[:retained]` and
            `out_scores[:retained]`.
    """
    candidate_count = len(candidates)
    if candidate_count == 0 or limit <= 0:
        return 0
    retained = 0
    for index in range(candidate_count):
        row_index = candidates[index]
        score = _cosine_similarity_row(rows, norms, query, query_norm, row_index)
        if not np.isfinite(score):
            continue
        if retained < limit:
            out_scores[retained] = score
            out_positions[retained] = row_index
            retained += 1
            if retained == limit:
                for heap_index in range(limit // 2 - 1, -1, -1):
                    _sift_min_float64(out_scores, out_positions, limit, heap_index)
        elif score > out_scores[0] or (score == out_scores[0] and row_index < out_positions[0]):
            out_scores[0] = score
            out_positions[0] = row_index
            _sift_min_float64(out_scores, out_positions, limit, 0)
    if retained < limit:
        for heap_index in range(retained // 2 - 1, -1, -1):
            _sift_min_float64(out_scores, out_positions, retained, heap_index)
    _heapsort_descending_float64(out_scores, out_positions, retained)
    return retained


# ---------------------------------------------------------------------------
# Quantization and norm helpers
# ---------------------------------------------------------------------------


@njit(inline="always")
def _quantize_int16_row(rows, out, row_index):
    dimension_count = rows.shape[1]
    max_abs = 0.0
    for dim in range(dimension_count):
        component = np.float64(rows[row_index, dim])
        abs_val = -component if component < 0.0 else component
        if abs_val > max_abs:
            max_abs = abs_val
    if max_abs == 0.0 or not np.isfinite(max_abs):
        for dim in range(dimension_count):
            out[row_index, dim] = np.int16(0)
        return
    scale = 32767.0 / max_abs
    for dim in range(dimension_count):
        rounded = np.rint(np.float64(rows[row_index, dim]) * scale)
        out[row_index, dim] = np.int16(
            32767.0 if rounded > 32767.0 else (-32767.0 if rounded < -32767.0 else rounded)
        )


@njit(cache=True)
def _quantize_int16_batch_serial(rows):
    out = np.empty(rows.shape, dtype=np.int16)
    for row_index in range(len(rows)):
        _quantize_int16_row(rows, out, row_index)
    return out


@njit(cache=True, parallel=True)
def _quantize_int16_batch_parallel(rows):
    out = np.empty(rows.shape, dtype=np.int16)
    for row_index in prange(len(rows)):
        _quantize_int16_row(rows, out, row_index)
    return out


def quantize_int16_batch(rows: np.ndarray) -> np.ndarray:
    """Symmetrically quantize a 2-D vector batch into signed `int16`.

    Scales each row by `32767 / max_abs`.

    Args:
        rows (numpy.ndarray): 2-D numeric array of shape `(N, dim)`.

    Returns:
        numpy.ndarray: Quantized `int16` array of shape `(N, dim)`.
    """
    if parallel_enabled(rows.size, _PAR_QUANT_OPS):
        return _quantize_int16_batch_parallel(rows)
    return _quantize_int16_batch_serial(rows)


@njit(inline="always")
def _quantize_int8_row(rows, out, row_index):
    dimension_count = rows.shape[1]
    max_abs = 0.0
    for dim in range(dimension_count):
        component = np.float64(rows[row_index, dim])
        abs_val = -component if component < 0.0 else component
        if abs_val > max_abs:
            max_abs = abs_val
    if max_abs == 0.0 or not np.isfinite(max_abs):
        for dim in range(dimension_count):
            out[row_index, dim] = np.int8(0)
        return
    scale = 127.0 / max_abs
    for dim in range(dimension_count):
        rounded = np.rint(np.float64(rows[row_index, dim]) * scale)
        out[row_index, dim] = np.int8(
            127.0 if rounded > 127.0 else (-127.0 if rounded < -127.0 else rounded)
        )


@njit(cache=True)
def _quantize_int8_batch_serial(rows):
    out = np.empty(rows.shape, dtype=np.int8)
    for row_index in range(len(rows)):
        _quantize_int8_row(rows, out, row_index)
    return out


@njit(cache=True, parallel=True)
def _quantize_int8_batch_parallel(rows):
    out = np.empty(rows.shape, dtype=np.int8)
    for row_index in prange(len(rows)):
        _quantize_int8_row(rows, out, row_index)
    return out


def quantize_int8_batch(rows: np.ndarray) -> np.ndarray:
    """Symmetrically quantize a 2-D vector batch into signed `int8`.

    Scales each row by `127 / max_abs`.

    Args:
        rows (numpy.ndarray): 2-D numeric array of shape `(N, dim)`.

    Returns:
        numpy.ndarray: Quantized `int8` array of shape `(N, dim)`.
    """
    if parallel_enabled(rows.size, _PAR_QUANT_OPS):
        return _quantize_int8_batch_parallel(rows)
    return _quantize_int8_batch_serial(rows)


@njit(cache=True)
def quantize_int16(vector: np.ndarray) -> np.ndarray:
    """Symmetrically quantize one vector into signed `int16` (`[-32767, 32767]`).

    Args:
        vector (numpy.ndarray): 1-D numeric vector of length `dim`.

    Returns:
        numpy.ndarray: Quantized 1-D `int16` array of length `dim` (zeros if
            input is zero or non-finite).
    """
    max_abs = 0.0
    for value in vector:
        component = np.float64(value)
        abs_val = -component if component < 0.0 else component
        if abs_val > max_abs:
            max_abs = abs_val
    if max_abs == 0.0 or not np.isfinite(max_abs):
        return np.zeros(len(vector), dtype=np.int16)
    quantized = np.empty(len(vector), dtype=np.int16)
    scale = 32767.0 / max_abs
    for dim in range(len(vector)):
        rounded = np.rint(np.float64(vector[dim]) * scale)
        quantized[dim] = np.int16(
            32767.0 if rounded > 32767.0 else (-32767.0 if rounded < -32767.0 else rounded)
        )
    return quantized


@njit(cache=True)
def quantize_int8(vector: np.ndarray) -> np.ndarray:
    """Symmetrically quantize one vector into signed `int8` (`[-127, 127]`).

    Args:
        vector (numpy.ndarray): 1-D numeric vector of length `dim`.

    Returns:
        numpy.ndarray: Quantized 1-D `int8` array of length `dim` (zeros if
            input is zero or non-finite).
    """
    max_abs = 0.0
    for value in vector:
        component = np.float64(value)
        abs_val = -component if component < 0.0 else component
        if abs_val > max_abs:
            max_abs = abs_val
    if max_abs == 0.0 or not np.isfinite(max_abs):
        return np.zeros(len(vector), dtype=np.int8)
    quantized = np.empty(len(vector), dtype=np.int8)
    scale = 127.0 / max_abs
    for dim in range(len(vector)):
        rounded = np.rint(np.float64(vector[dim]) * scale)
        quantized[dim] = np.int8(
            127.0 if rounded > 127.0 else (-127.0 if rounded < -127.0 else rounded)
        )
    return quantized


@njit(cache=True)
def _row_norms_serial(rows):
    row_count = len(rows)
    dimension_count = rows.shape[1]
    norms = np.zeros(row_count, dtype=np.float64)
    for row_index in range(row_count):
        squared_sum = 0.0
        for dim in range(dimension_count):
            component = np.float64(rows[row_index, dim])
            squared_sum += component * component
        norm = np.sqrt(squared_sum)
        if np.isfinite(norm) and norm > 0.0:
            norms[row_index] = norm
    return norms


@njit(cache=True, parallel=True)
def _row_norms_parallel(rows):
    row_count = len(rows)
    dimension_count = rows.shape[1]
    norms = np.zeros(row_count, dtype=np.float64)
    for row_index in prange(row_count):
        squared_sum = 0.0
        for dim in range(dimension_count):
            component = np.float64(rows[row_index, dim])
            squared_sum += component * component
        norm = np.sqrt(squared_sum)
        if np.isfinite(norm) and norm > 0.0:
            norms[row_index] = norm
    return norms


def row_norms(rows: np.ndarray) -> np.ndarray:
    """Compute exact `float64` L2 norms for each row.

    Returns `0.0` for zero or non-finite rows.

    Args:
        rows (numpy.ndarray): 2-D numeric array of shape `(N, dim)`.

    Returns:
        numpy.ndarray: 1-D `float64` norm array of length `N`.
    """
    if parallel_enabled(len(rows) * rows.shape[1], _PAR_NORM_OPS):
        return _row_norms_parallel(rows)
    return _row_norms_serial(rows)
