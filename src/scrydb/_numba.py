"""Optional compiled kernels for repeated float searches."""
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
