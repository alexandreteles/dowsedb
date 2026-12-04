"""Numerical kernels for quantization, exact search and reranking."""
import heapq

import numpy as np
from numba import njit

# A block stores each coordinate of 64 documents contiguously for SIMD.
PACKED_ROWS = 64


@njit(cache=True, fastmath={"contract"})
def packed_scores(blocks, query):
    scores = np.empty((len(blocks), PACKED_ROWS), np.float32)
    totals = np.empty(PACKED_ROWS, np.float32)
    stop = len(query) // 4 * 4
    for block in range(len(blocks)):
        totals[:] = 0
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
        scores[block] = totals
    return scores.ravel()


@njit(cache=True, fastmath={"reassoc", "contract"})
def dot_rows(rows, query, positions=None):
    count = len(rows) if positions is None else len(positions)
    scores = np.empty(count, dtype=np.float32)
    for i in range(count):
        row = i if positions is None else positions[i]
        dot = np.float32(0)
        for j in range(len(query)):
            dot += rows[row, j] * query[j]
        scores[i] = dot
    return scores


@njit(cache=True)
def winners(scores, k):
    heap = [(scores[i], -i) for i in range(k)]
    heapq.heapify(heap)
    for i in range(k, len(scores)):
        if scores[i] > heap[0][0]:
            heapq.heapreplace(heap, (scores[i], -i))
    heap.sort(reverse=True)
    return np.array([-position for _, position in heap], dtype=np.intp)


@njit(cache=True)
def quantize_int8(vector):
    squared = np.float32(0)
    for value in vector:
        squared += value * value
    norm = np.sqrt(squared)
    if norm == 0:
        return np.where(vector < 0, -128, 127).astype(np.int8)
    step = np.float32(2 / 255)
    unit = vector / norm
    return np.clip((unit.astype(np.float64) + 1) / step - 128, -128, 127).astype(np.int8)


@njit(cache=True)
def cosine_distances(rows, query):
    query = query.astype(np.float64)
    norm = np.sqrt(np.sum(query * query))
    distances = np.full(len(rows), np.inf, dtype=np.float32)
    for i, row in enumerate(rows):
        dot, squared = 0.0, 0.0
        for j, value in enumerate(row):
            v = np.float64(value)
            dot += v * query[j]
            squared += v * v
        denominator = norm * np.sqrt(squared)
        if denominator > 0 and np.isfinite(denominator):
            distances[i] = 1 - min(1.0, max(-1.0, dot / denominator))
    return distances
