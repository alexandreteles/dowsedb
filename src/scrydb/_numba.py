"""Numerical kernels for quantization, exact vector search, and automatic multi-core execution."""
from __future__ import annotations

import heapq
import os

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

# A block stores each coordinate of 64 documents contiguously for SIMD.
PACKED_ROWS = 64

# Workload thresholds below which serial execution avoids thread-pool overhead.
_PAR_PACKED_BLOCKS = 256
_PAR_DOT_OPS = 2_000_000
_PAR_HAMMING_ROWS = 32_768
_PAR_NORM_OPS = 2_000_000


def _read_cgroup_v2_limit() -> "int | None":
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as f:
            parts = f.read().split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def _read_cgroup_v1_limit() -> "int | None":
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="ascii") as fq:
            quota = int(fq.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="ascii") as fp:
            period = int(fp.read().strip())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def _cgroup_cpu_limit() -> "int | None":
    # Respect container CPU quotas on Linux (cgroup v2, then v1).
    limit = _read_cgroup_v2_limit()
    return limit if limit is not None else _read_cgroup_v1_limit()


def _detect_cores() -> int:
    numba_max = max(1, int(get_num_threads()))
    env = os.environ.get("NUMBA_NUM_THREADS")
    if env is not None:
        try:
            requested = int(env)
            if requested >= 1:
                return min(requested, numba_max)
        except ValueError:
            pass
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    limit = _cgroup_cpu_limit()
    if limit is not None:
        cores = min(cores, limit)
    return max(1, min(cores, numba_max))


_DETECTED_CORES = _detect_cores()
if _DETECTED_CORES < get_num_threads():
    set_num_threads(_DETECTED_CORES)


def available_cores() -> int:
    """Return the active CPU core count available to Numba kernels."""
    return max(1, min(_DETECTED_CORES, int(get_num_threads())))


def parallel_enabled(work: int, threshold: int) -> bool:
    """True when >1 core is available and *work* justifies parallel dispatch."""
    return available_cores() > 1 and work >= threshold


@njit(cache=True, fastmath={"contract"})
def _packed_scores_ser(blocks, query):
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
            qv = query[dim]
            for lane in range(PACKED_ROWS):
                totals[lane] += blocks[block, dim, lane] * qv
    return scores.ravel()


@njit(cache=True, fastmath={"contract"}, parallel=True)
def _packed_scores_par(blocks, query):
    scores = np.zeros((len(blocks), PACKED_ROWS), np.float32)
    stop = len(query) // 4 * 4
    for block in prange(len(blocks)):
        totals = scores[block]
        for dim in range(0, stop, 4):
            q0, q1 = query[dim], query[dim + 1]
            q2, q3 = query[dim + 2], query[dim + 3]
            for lane in range(PACKED_ROWS):
                first = blocks[block, dim, lane] * q0 + blocks[block, dim + 1, lane] * q1
                second = blocks[block, dim + 2, lane] * q2 + blocks[block, dim + 3, lane] * q3
                totals[lane] += first + second
        for dim in range(stop, len(query)):
            qv = query[dim]
            for lane in range(PACKED_ROWS):
                totals[lane] += blocks[block, dim, lane] * qv
    return scores.ravel()


def packed_scores(blocks, query):
    if parallel_enabled(len(blocks), _PAR_PACKED_BLOCKS):
        return _packed_scores_par(blocks, query)
    return _packed_scores_ser(blocks, query)


@njit(cache=True, fastmath={"reassoc", "contract"})
def _dot_rows_scaled_ser(rows, inv_norms, query):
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


@njit(cache=True, fastmath={"reassoc", "contract"}, parallel=True)
def _dot_rows_scaled_par(rows, inv_norms, query):
    count = len(rows)
    dim = len(query)
    scores = np.empty(count, dtype=np.float32)
    for i in prange(count):
        scale = inv_norms[i]
        if scale == 0.0:
            scores[i] = np.float32(-np.inf)
            continue
        dot = np.float32(0.0)
        for j in range(dim):
            dot += np.float32(rows[i, j]) * query[j]
        scores[i] = dot * scale
    return scores


def dot_rows_scaled(rows, inv_norms, query):
    if parallel_enabled(len(rows) * len(query), _PAR_DOT_OPS):
        return _dot_rows_scaled_par(rows, inv_norms, query)
    return _dot_rows_scaled_ser(rows, inv_norms, query)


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
def _maxheap_sift_down(dists, pos, size, i):
    """Maintain a max-heap on (dist, pos) so the worst retained hit sits at root 0."""
    while True:
        left = 2 * i + 1
        if left >= size:
            break
        worst = left
        right = left + 1
        if right < size:
            if dists[right] > dists[left] or (dists[right] == dists[left] and pos[right] > pos[left]):
                worst = right
        if dists[worst] > dists[i] or (dists[worst] == dists[i] and pos[worst] > pos[i]):
            dists[i], dists[worst] = dists[worst], dists[i]
            pos[i], pos[worst] = pos[worst], pos[i]
            i = worst
        else:
            break


@njit(cache=True)
def _heapsort_hamming_asc(out_dists, out_pos, got):
    for end in range(got - 1, 0, -1):
        out_dists[0], out_dists[end] = out_dists[end], out_dists[0]
        out_pos[0], out_pos[end] = out_pos[end], out_pos[0]
        _maxheap_sift_down(out_dists, out_pos, end, 0)


@njit(cache=True)
def _hamming_range_topk(rows, query, start, stop, k, out_pos, out_dists):
    """Exact top-k smallest Hamming distances over rows[start:stop], breaking ties by row index."""
    span = stop - start
    if span <= 0 or k <= 0:
        return 0
    got = k if span >= k else span
    for i in range(got):
        row = start + i
        out_dists[i] = np.int32(_hamming_row(rows, row, query))
        out_pos[i] = np.int64(row)
    for i in range(got // 2 - 1, -1, -1):
        _maxheap_sift_down(out_dists, out_pos, got, i)
    for row in range(start + got, stop):
        d = np.int32(_hamming_row(rows, row, query))
        if d < out_dists[0]:
            out_dists[0] = d
            out_pos[0] = np.int64(row)
            _maxheap_sift_down(out_dists, out_pos, got, 0)
    _heapsort_hamming_asc(out_dists, out_pos, got)
    return got


@njit(cache=True)
def _hamming_topk_ser(rows, query, k):
    n = len(rows)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int32)
    got = min(k, n)
    pos = np.empty(got, dtype=np.int64)
    dists = np.empty(got, dtype=np.int32)
    _hamming_range_topk(rows, query, 0, n, got, pos, dists)
    return pos.astype(np.intp), dists


@njit(cache=True)
def _merge_hamming_chunks(c_pos, c_dists, c_len, got):
    out_pos = np.empty(got, dtype=np.int64)
    out_dists = np.empty(got, dtype=np.int32)
    filled = 0
    for ci in range(len(c_len)):
        for j in range(c_len[ci]):
            d, p = c_dists[ci, j], c_pos[ci, j]
            if filled < got:
                out_dists[filled] = d
                out_pos[filled] = p
                filled += 1
                if filled == got:
                    for idx in range(got // 2 - 1, -1, -1):
                        _maxheap_sift_down(out_dists, out_pos, got, idx)
            elif d < out_dists[0] or (d == out_dists[0] and p < out_pos[0]):
                out_dists[0] = d
                out_pos[0] = p
                _maxheap_sift_down(out_dists, out_pos, got, 0)
    _heapsort_hamming_asc(out_dists, out_pos, filled)
    return out_pos[:filled].astype(np.intp), out_dists[:filled]


@njit(cache=True, parallel=True)
def _hamming_topk_par(rows, query, k):
    n = len(rows)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int32)
    got = min(k, n)
    n_chunks = 64
    chunk = (n + n_chunks - 1) // n_chunks
    c_pos = np.empty((n_chunks, got), dtype=np.int64)
    c_dists = np.empty((n_chunks, got), dtype=np.int32)
    c_len = np.zeros(n_chunks, dtype=np.int64)
    for ci in prange(n_chunks):
        s = ci * chunk
        e = min(n, s + chunk)
        if s < e:
            c_len[ci] = _hamming_range_topk(rows, query, s, e, got, c_pos[ci], c_dists[ci])
    return _merge_hamming_chunks(c_pos, c_dists, c_len, got)


@njit(cache=True, parallel=True)
def _hamming_dists_par(rows, query):
    n = len(rows)
    dists = np.empty(n, dtype=np.int32)
    for i in prange(n):
        dists[i] = np.int32(_hamming_row(rows, i, query))
    return dists


def hamming_topk(rows, query, k):
    n = len(rows)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int32)
    if parallel_enabled(n, _PAR_HAMMING_ROWS):
        if k <= 256:
            return _hamming_topk_par(rows, query, k)
        dists = _hamming_dists_par(rows, query)
        pos = winners(-dists.astype(np.float64), k)
        return pos, dists[pos]
    return _hamming_topk_ser(rows, query, k)


@njit(cache=True, parallel=True)
def _hamming_batch_par(rows, queries, k):
    nq = len(queries)
    got = min(k, len(rows))
    out_pos = np.empty((nq, got), dtype=np.int64)
    out_dists = np.empty((nq, got), dtype=np.int32)
    for qi in prange(nq):
        _hamming_range_topk(rows, queries[qi], 0, len(rows), got, out_pos[qi], out_dists[qi])
    return out_pos, out_dists


def hamming_batch(rows, queries, k):
    nq = len(queries)
    if k <= 0 or len(rows) == 0 or nq == 0:
        return np.empty((nq, 0), dtype=np.intp), np.empty((nq, 0), dtype=np.int32)
    if nq == 1:
        pos, dists = hamming_topk(rows, queries[0], k)
        return pos.reshape(1, -1), dists.reshape(1, -1)
    if parallel_enabled(nq * len(rows), _PAR_HAMMING_ROWS):
        pos, dists = _hamming_batch_par(rows, queries, k)
        return pos.astype(np.intp), dists
    got = min(k, len(rows))
    out_pos = np.empty((nq, got), dtype=np.intp)
    out_dists = np.empty((nq, got), dtype=np.int32)
    for qi in range(nq):
        out_pos[qi], out_dists[qi] = _hamming_topk_ser(rows, queries[qi], got)
    return out_pos, out_dists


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
def _row_norms_ser(rows):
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


@njit(cache=True, parallel=True)
def _row_norms_par(rows):
    count = len(rows)
    dim = rows.shape[1]
    out = np.zeros(count, dtype=np.float64)
    for i in prange(count):
        squared = 0.0
        for j in range(dim):
            v = np.float64(rows[i, j])
            squared += v * v
        norm = np.sqrt(squared)
        if np.isfinite(norm) and norm > 0.0:
            out[i] = norm
    return out


def row_norms(rows):
    if parallel_enabled(len(rows) * rows.shape[1], _PAR_NORM_OPS):
        return _row_norms_par(rows)
    return _row_norms_ser(rows)
