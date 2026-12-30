"""Exact binary Hamming distance kernels over 64-bit padded bit-vectors.

Uses SWAR 64-bit popcount and bounded max-heaps to find exact smallest
Hamming distances with deterministic tie-breaking by ascending row position.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba import njit, prange

from .parallel import parallel_enabled

if TYPE_CHECKING:
    from collections.abc import Callable

_PAR_HAMMING_ROWS = 32_768


@njit(inline="always")
def _popcount_u64(bits):
    """SWAR popcount of one 64-bit word."""
    bits = bits - ((bits >> np.uint64(1)) & np.uint64(0x5555555555555555))
    bits = (bits & np.uint64(0x3333333333333333)) + (
        (bits >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    bits = (bits + (bits >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (bits * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(inline="always")
def _hamming_distance_row(rows, row_index, query):
    distance = np.uint64(0)
    for word_index in range(rows.shape[1]):
        distance += _popcount_u64(rows[row_index, word_index] ^ query[word_index])
    return np.int64(distance)


@njit(cache=True)
def _sift_max_hamming(distances, positions, heap_size, root):
    """Max-heap on (distance, position) so the worst retained hit sits at root."""
    while True:
        left = 2 * root + 1
        if left >= heap_size:
            break
        worst = left
        right = left + 1
        if right < heap_size and (
            distances[right] > distances[left]
            or (distances[right] == distances[left] and positions[right] > positions[left])
        ):
            worst = right
        if distances[worst] > distances[root] or (
            distances[worst] == distances[root] and positions[worst] > positions[root]
        ):
            distances[root], distances[worst] = distances[worst], distances[root]
            positions[root], positions[worst] = positions[worst], positions[root]
            root = worst
        else:
            break


@njit(cache=True)
def _heapsort_ascending_hamming(distances, positions, count):
    for end in range(count - 1, 0, -1):
        distances[0], distances[end] = distances[end], distances[0]
        positions[0], positions[end] = positions[end], positions[0]
        _sift_max_hamming(distances, positions, end, 0)


@njit(cache=True)
def _hamming_range_topk(rows, query, start, stop, limit, out_positions, out_distances):
    """Exact top-*limit* smallest Hamming distances over ``rows[start:stop]``."""
    span = stop - start
    if span <= 0 or limit <= 0:
        return 0
    retained = limit if span >= limit else span
    for offset in range(retained):
        row_index = start + offset
        out_distances[offset] = np.int32(_hamming_distance_row(rows, row_index, query))
        out_positions[offset] = np.int64(row_index)
    for heap_index in range(retained // 2 - 1, -1, -1):
        _sift_max_hamming(out_distances, out_positions, retained, heap_index)
    for row_index in range(start + retained, stop):
        distance = np.int32(_hamming_distance_row(rows, row_index, query))
        if distance < out_distances[0]:
            out_distances[0] = distance
            out_positions[0] = np.int64(row_index)
            _sift_max_hamming(out_distances, out_positions, retained, 0)
    _heapsort_ascending_hamming(out_distances, out_positions, retained)
    return retained


@njit(cache=True)
def _hamming_topk_serial(rows, query, limit):
    row_count = len(rows)
    if limit <= 0 or row_count == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int32)
    retained = min(limit, row_count)
    positions = np.empty(retained, dtype=np.int64)
    distances = np.empty(retained, dtype=np.int32)
    _hamming_range_topk(rows, query, 0, row_count, retained, positions, distances)
    return positions.astype(np.intp), distances


@njit(cache=True)
def _merge_hamming_chunks(chunk_positions, chunk_distances, chunk_lengths, limit):
    out_positions = np.empty(limit, dtype=np.int64)
    out_distances = np.empty(limit, dtype=np.int32)
    filled = 0
    for chunk_index in range(len(chunk_lengths)):
        for item_index in range(chunk_lengths[chunk_index]):
            distance = chunk_distances[chunk_index, item_index]
            position = chunk_positions[chunk_index, item_index]
            if filled < limit:
                out_distances[filled] = distance
                out_positions[filled] = position
                filled += 1
                if filled == limit:
                    for heap_index in range(limit // 2 - 1, -1, -1):
                        _sift_max_hamming(out_distances, out_positions, limit, heap_index)
            elif distance < out_distances[0] or (
                distance == out_distances[0] and position < out_positions[0]
            ):
                out_distances[0] = distance
                out_positions[0] = position
                _sift_max_hamming(out_distances, out_positions, limit, 0)
    _heapsort_ascending_hamming(out_distances, out_positions, filled)
    return out_positions[:filled].astype(np.intp), out_distances[:filled]


@njit(cache=True, parallel=True)
def _hamming_topk_parallel(rows, query, limit):
    row_count = len(rows)
    if limit <= 0 or row_count == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int32)
    retained = min(limit, row_count)
    chunk_count = 64
    chunk_size = (row_count + chunk_count - 1) // chunk_count
    chunk_positions = np.empty((chunk_count, retained), dtype=np.int64)
    chunk_distances = np.empty((chunk_count, retained), dtype=np.int32)
    chunk_lengths = np.zeros(chunk_count, dtype=np.int64)
    for chunk_index in prange(chunk_count):
        start = chunk_index * chunk_size
        stop = min(row_count, start + chunk_size)
        if start < stop:
            chunk_lengths[chunk_index] = _hamming_range_topk(
                rows,
                query,
                start,
                stop,
                retained,
                chunk_positions[chunk_index],
                chunk_distances[chunk_index],
            )
    return _merge_hamming_chunks(chunk_positions, chunk_distances, chunk_lengths, retained)


@njit(cache=True, parallel=True)
def _hamming_distances_parallel(rows, query):
    row_count = len(rows)
    distances = np.empty(row_count, dtype=np.int32)
    for row_index in prange(row_count):
        distances[row_index] = np.int32(_hamming_distance_row(rows, row_index, query))
    return distances


@njit(cache=True, parallel=True)
def _hamming_batch_parallel(rows, queries, limit):
    query_count = len(queries)
    retained = min(limit, len(rows))
    out_positions = np.empty((query_count, retained), dtype=np.int64)
    out_distances = np.empty((query_count, retained), dtype=np.int32)
    for query_index in prange(query_count):
        _hamming_range_topk(
            rows,
            queries[query_index],
            0,
            len(rows),
            retained,
            out_positions[query_index],
            out_distances[query_index],
        )
    return out_positions, out_distances


def hamming_topk(
    rows: np.ndarray,
    query: np.ndarray,
    limit: int,
    select_winners: Callable[[np.ndarray, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact top-`limit` row positions and smallest Hamming distances.

    Args:
        rows (numpy.ndarray): 2-D `uint64` array of shape `(N, words)`.
        query (numpy.ndarray): 1-D `uint64` array of shape `(words,)`.
        limit (int): Maximum number of hits to return.
        select_winners (Callable[[numpy.ndarray, int], numpy.ndarray]):
            Top-`k` selector used for large parallel `limit > 256` scans.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: `(positions, distances)` with
            dtypes `intp` and `int32`, ordered by ascending distance and
            ascending position.
    """
    row_count = len(rows)
    if limit <= 0 or row_count == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int32)
    if parallel_enabled(row_count, _PAR_HAMMING_ROWS):
        if limit <= 256:
            return _hamming_topk_parallel(rows, query, limit)
        distances = _hamming_distances_parallel(rows, query)
        positions = select_winners(-distances.astype(np.float64), limit)
        return positions, distances[positions]
    return _hamming_topk_serial(rows, query, limit)


def hamming_batch(
    rows: np.ndarray,
    queries: np.ndarray,
    limit: int,
    select_winners: Callable[[np.ndarray, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact top-`limit` Hamming hits for a batch of binary queries.

    Args:
        rows (numpy.ndarray): 2-D `uint64` document matrix of shape `(N, words)`.
        queries (numpy.ndarray): 2-D `uint64` query matrix of shape `(Q, words)`.
        limit (int): Maximum number of hits per query.
        select_winners (Callable[[numpy.ndarray, int], numpy.ndarray]):
            Top-`k` selector forwarded to `hamming_topk` when `Q == 1`.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: `(positions, distances)` arrays
            with shape `(Q, min(limit, N))` and dtypes `intp` and `int32`.
    """
    query_count = len(queries)
    if limit <= 0 or len(rows) == 0 or query_count == 0:
        return np.empty((query_count, 0), dtype=np.intp), np.empty((query_count, 0), dtype=np.int32)
    if query_count == 1:
        positions, distances = hamming_topk(rows, queries[0], limit, select_winners)
        return positions.reshape(1, -1), distances.reshape(1, -1)
    if parallel_enabled(query_count * len(rows), _PAR_HAMMING_ROWS):
        positions, distances = _hamming_batch_parallel(rows, queries, limit)
        return positions.astype(np.intp), distances
    retained = min(limit, len(rows))
    out_positions = np.empty((query_count, retained), dtype=np.intp)
    out_distances = np.empty((query_count, retained), dtype=np.int32)
    for query_index in range(query_count):
        out_positions[query_index], out_distances[query_index] = _hamming_topk_serial(
            rows, queries[query_index], retained
        )
    return out_positions, out_distances


@njit(cache=True)
def hamming_selected(rows: np.ndarray, query: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Compute Hamming distances for a selected subset of row positions.

    Args:
        rows (numpy.ndarray): 2-D `uint64` document matrix of shape `(N, words)`.
        query (numpy.ndarray): 1-D `uint64` query vector of shape `(words,)`.
        positions (numpy.ndarray): 1-D integer array of row indices to score.

    Returns:
        numpy.ndarray: 1-D `int32` Hamming distances aligned with `positions`.
    """
    count = len(positions)
    distances = np.empty(count, dtype=np.int32)
    for index in range(count):
        distances[index] = np.int32(_hamming_distance_row(rows, positions[index], query))
    return distances
