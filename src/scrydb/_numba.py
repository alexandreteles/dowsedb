"""Numerical kernels for quantization, exact vector search, and reranking."""
from __future__ import annotations

import heapq

import numpy as np
from numba import njit

# A block stores each coordinate of 64 documents contiguously for SIMD.
PACKED_ROWS = 64


@njit(cache=True, fastmath={"contract"})
def packed_scores(blocks, query):
    scores = np.zeros((len(blocks), PACKED_ROWS), np.float32)
    stop = len(query) // 4 * 4
    for block in range(len(blocks)):
        totals = scores[block]
        # Accumulate four coordinates before writing each running total.
        for dim in range(0, stop, 4):
            q0, q1 = query[dim], query[dim + 1]
            q2, q3 = query[dim + 2], query[dim + 3]
            for lane in range(PACKED_ROWS):
                first = blocks[block, dim, lane] * q0 + blocks[block, dim + 1, lane] * q1
                second = blocks[block, dim + 2, lane] * q2 + blocks[block, dim + 3, lane] * q3
                totals[lane] += first + second
        for dim in range(stop, len(query)):
            for lane in range(PACKED_ROWS):
                totals[lane] += blocks[block, dim, lane] * query[dim]
    return scores.ravel()


@njit(cache=True, fastmath={"reassoc", "contract"})
def dot_rows_scaled(rows, inv_norms, query):
    count = len(rows)
    dim = len(query)
    scores = np.empty(count, dtype=np.float32)
    for i in range(count):
        scale = inv_norms[i]
        if scale == 0.0:
            scores[i] = np.float32(-np.inf)
            continue
        dot = np.float32(0.0)
        for j in range(dim):
            dot += np.float32(rows[i, j]) * query[j]
        scores[i] = dot * scale
    return scores


@njit(cache=True)
def cosine_similarities(rows, norms, query, q_norm, positions=None):
    count = len(rows) if positions is None else len(positions)
    dim = len(query)
    scores = np.full(count, -np.inf, dtype=np.float64)
    if q_norm <= 0.0 or not np.isfinite(q_norm):
        return scores
    for i in range(count):
        row = i if positions is None else positions[i]
        denom = norms[row] * q_norm
        if denom <= 0.0 or not np.isfinite(denom):
            continue
        dot = 0.0
        for j in range(dim):
            dot += np.float64(rows[row, j]) * query[j]
        scores[i] = max(-1.0, min(1.0, dot / denom))
    return scores


@njit(cache=True)
def winners(scores, k):
    n = len(scores)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp)
    if k > n:
        k = n
    heap = [(scores[i], -i) for i in range(k)]
    heapq.heapify(heap)
    for i in range(k, n):
        if scores[i] > heap[0][0]:
            heapq.heapreplace(heap, (scores[i], -i))
    heap.sort(reverse=True)
    return np.array([-position for _, position in heap], dtype=np.intp)


@njit(cache=True)
def _popcnt64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def _hamming_row(rows, row_idx, query):
    d = np.uint64(0)
    for w in range(rows.shape[1]):
        d += _popcnt64(rows[row_idx, w] ^ query[w])
    return np.int64(d)


@njit(cache=True)
def hamming_topk(rows, query, k):
    n = len(rows)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int32)
    k = min(k, n)
    # Store (-distance, -position) in a min-heap so smaller distance and smaller position win.
    heap = [(-_hamming_row(rows, i, query), -np.int64(i)) for i in range(k)]
    heapq.heapify(heap)
    for i in range(k, n):
        neg_d = -_hamming_row(rows, i, query)
        if neg_d > heap[0][0]:
            heapq.heapreplace(heap, (neg_d, -np.int64(i)))
    heap.sort(reverse=True)
    positions = np.empty(k, dtype=np.intp)
    dists = np.empty(k, dtype=np.int32)
    for i in range(k):
        dists[i] = np.int32(-heap[i][0])
        positions[i] = np.intp(-heap[i][1])
    return positions, dists


@njit(cache=True)
def hamming_selected(rows, query, positions):
    count = len(positions)
    dists = np.empty(count, dtype=np.int32)
    for i in range(count):
        dists[i] = np.int32(_hamming_row(rows, positions[i], query))
    return dists


@njit(cache=True)
def quantize_int8(vector):
    squared = 0.0
    for value in vector:
        v = np.float64(value)
        squared += v * v
    norm = np.sqrt(squared)
    if norm == 0.0 or not np.isfinite(norm):
        return np.zeros(len(vector), dtype=np.int8)
    out = np.empty(len(vector), dtype=np.int8)
    inv_norm = 127.0 / norm
    for i in range(len(vector)):
        scaled = np.rint(np.float64(vector[i]) * inv_norm)
        if scaled > 127.0:
            scaled = 127.0
        elif scaled < -127.0:
            scaled = -127.0
        out[i] = np.int8(scaled)
    return out


@njit(cache=True)
def row_norms(rows):
    count = len(rows)
    dim = rows.shape[1]
    out = np.zeros(count, dtype=np.float64)
    for i in range(count):
        squared = 0.0
        for j in range(dim):
            v = np.float64(rows[i, j])
            squared += v * v
        norm = np.sqrt(squared)
        if np.isfinite(norm) and norm > 0.0:
            out[i] = norm
    return out
