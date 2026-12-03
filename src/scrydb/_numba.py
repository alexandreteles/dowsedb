"""Numerical kernels for quantization, exact search and reranking."""
import heapq

import numpy as np
from numba import njit


@njit(cache=True, fastmath={"reassoc", "contract"})
def dot_rows(rows, query):
    scores = np.empty(len(rows), dtype=np.float32)
    for i in range(len(rows)):
        dot = np.float32(0)
        for j in range(len(query)):
            dot += rows[i, j] * query[j]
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
