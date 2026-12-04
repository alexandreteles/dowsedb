"""Exact binary, int8, and float vector search over in-memory or mapped matrices."""
from __future__ import annotations

import numpy as np

from ._ivf import IVF_MIN_DOCS, IVFIndex
from ._numba import (
    PACKED_ROWS,
    cosine_similarities,
    dot_rows_scaled,
    hamming_batch,
    hamming_selected,
    packed_scores,
    row_norms,
    winners,
)

_MIN_WINDOW_BUDGET = 16 * 1024 * 1024
_F32_EPS = np.finfo(np.float32).eps


def workspace(conn) -> int:
    pages, = conn.execute("PRAGMA cache_size").fetchone()
    if pages < 0:
        return -pages * 1024
    return max(1, pages) * conn.execute("PRAGMA page_size").fetchone()[0]


def _allocate(directory, name, shape, dtype):
    if directory is None:
        return np.empty(shape, dtype=dtype)
    if shape[0] == 0:
        arr = np.empty(shape, dtype=dtype)
        np.save(directory / name, arr)
        return arr
    return np.lib.format.open_memmap(directory / name, mode="w+", dtype=dtype, shape=shape)


def _open_array(path):
    try:
        return np.load(path, mmap_mode="r")
    except ValueError:
        return np.load(path)


def _pack_float(rows, norms, directory, budget):
    count, dim = rows.shape
    if count == 0 or not np.all(norms > 0.0):
        return None, None
    width = PACKED_ROWS * max(1, budget // (PACKED_ROWS * dim * 16))
    peaks = np.zeros(dim, dtype=np.float64)
    for start in range(0, count, width):
        stop = min(count, start + width)
        unit = rows[start:stop].astype(np.float64) / norms[start:stop, None]
        peaks = np.maximum(peaks, np.abs(unit).max(axis=0))
    if not np.isfinite(peaks).all():
        return None, None
    if count >= IVF_MIN_DOCS:
        return None, IVFIndex.build(rows, norms, peaks, directory, budget)

    scales = np.maximum((peaks / 127.0).astype(np.float32), np.finfo(np.float32).tiny)
    scales64 = scales.astype(np.float64)
    blocks = (count + PACKED_ROWS - 1) // PACKED_ROWS
    packed = np.lib.format.open_memmap(
        directory / "float-i8.npy", mode="w+", dtype=np.int8, shape=(blocks, dim, PACKED_ROWS)
    )
    for start in range(0, count, width):
        stop = min(count, start + width)
        unit = rows[start:stop].astype(np.float64) / norms[start:stop, None]
        dest = packed[start // PACKED_ROWS:(start + width) // PACKED_ROWS]
        codes = np.zeros((len(dest), PACKED_ROWS, dim), dtype=np.int8)
        quant = np.clip(np.rint(unit / scales64), -127.0, 127.0).astype(np.int8)
        codes.reshape(-1, dim)[:stop - start] = quant
        dest[:] = codes.swapaxes(1, 2)
    np.save(directory / "float-scales.npy", scales)
    return (packed, scales), None


def _prepare_query(query_arr):
    q64 = np.asarray(query_arr, dtype=np.float64)
    norm = float(np.sqrt(np.dot(q64, q64)))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    return q64, norm, q64 / norm


def _merge_topk(prev_pos, prev_scores, cand_pos, cand_scores, k):
    valid = np.isfinite(cand_scores)
    if not valid.any():
        return prev_pos, prev_scores
    pos = np.concatenate((prev_pos, cand_pos[valid])) if len(prev_pos) else cand_pos[valid]
    scores = np.concatenate((prev_scores, cand_scores[valid])) if len(prev_scores) else cand_scores[valid]
    order = np.lexsort((pos, -scores))[:k]
    return pos[order], scores[order]


class _VectorMatrix:
    """Base matrix storing document rowids in ascending document-ID order."""

    def __init__(self, keys, rows):
        self.keys = keys
        self.rows = rows
        self._rowid_index = None

    def positions_for_rowids(self, rowids) -> np.ndarray:
        if len(self.keys) == 0 or len(rowids) == 0:
            return np.empty(0, dtype=np.intp)
        if self._rowid_index is None:
            if len(self.keys) <= 1 or np.all(self.keys[:-1] <= self.keys[1:]):
                self._rowid_index = (self.keys, None)
            else:
                order = np.argsort(self.keys)
                self._rowid_index = (self.keys[order], order)
        sorted_ids, order = self._rowid_index
        targets = np.asarray(rowids, dtype=np.int64)
        idx = np.searchsorted(sorted_ids, targets)
        clamped = np.minimum(idx, len(sorted_ids) - 1)
        valid = (idx < len(sorted_ids)) & (sorted_ids[clamped] == targets)
        matched = idx[valid]
        positions = matched if order is None else order[matched]
        # Unique + ascending position keeps tie-breaking in ascending document-ID order.
        return np.unique(positions)


class BinaryMatrix(_VectorMatrix):
    """Exact Hamming search over 64-bit padded binary vectors."""

    def __init__(self, keys, rows, byte_width: int):
        super().__init__(keys, rows)
        self.byte_width = byte_width
        self.words = rows.shape[1]

    @classmethod
    def read(cls, conn, dim: int, directory=None) -> "BinaryMatrix":
        byte_width = (dim + 7) // 8
        words = max(1, (byte_width + 7) // 8)
        count, = conn.execute(
            "SELECT count(*) FROM vec_documents_binary v JOIN documents d ON d.rowid = v.rowid"
        ).fetchone()
        keys = _allocate(directory, "binary-rowids.npy", (count,), np.int64)
        rows = _allocate(directory, "binary.npy", (count, words), np.uint64)
        if count:
            budget = max(_MIN_WINDOW_BUDGET, workspace(conn))
            block = max(1, budget // (words * 8 + 16))
            cursor = conn.execute(
                "SELECT d.rowid, v.embedding FROM vec_documents_binary v "
                "JOIN documents d ON d.rowid = v.rowid ORDER BY d.id"
            )
            start = 0
            while batch := cursor.fetchmany(block):
                ids, blobs = zip(*batch)
                stop = start + len(batch)
                keys[start:stop] = ids
                raw = np.frombuffer(b"".join(blobs), dtype=np.uint8).reshape(len(batch), byte_width)
                if byte_width == words * 8:
                    rows[start:stop] = raw.view(np.uint64)
                else:
                    padded = np.zeros((len(batch), words * 8), dtype=np.uint8)
                    padded[:, :byte_width] = raw
                    rows[start:stop] = padded.view(np.uint64)
                start = stop
        return cls(keys, rows, byte_width)

    @classmethod
    def open(cls, directory, dim: int) -> "BinaryMatrix":
        keys = _open_array(directory / "binary-rowids.npy")
        rows = _open_array(directory / "binary.npy")
        return cls(keys, rows, (dim + 7) // 8)

    def _query_words(self, blob: bytes) -> np.ndarray:
        padded = np.zeros(self.words * 8, dtype=np.uint8)
        padded[:self.byte_width] = np.frombuffer(blob, dtype=np.uint8)
        return padded.view(np.uint64)

    def search(self, query_blobs: list[bytes], k: int, _budget: int = 0, *, nprobe: "int | None" = None):
        if k <= 0 or len(self.rows) == 0 or not query_blobs:
            return [([], []) for _ in query_blobs]
        q_words = np.stack([self._query_words(blob) for blob in query_blobs])
        pos_mat, dist_mat = hamming_batch(self.rows, q_words, k)
        return [
            (self.keys[pos_mat[i]].tolist(), dist_mat[i].tolist())
            for i in range(len(query_blobs))
        ]

    def score_rowids(self, query_blob: bytes, rowids, k: int):
        if k <= 0:
            return [], []
        positions = self.positions_for_rowids(rowids)
        if len(positions) == 0:
            return [], []
        dists = hamming_selected(self.rows, self._query_words(query_blob), positions)
        top = winners(-dists.astype(np.float64), k)
        return self.keys[positions[top]].tolist(), dists[top].tolist()


class _CosineMatrix(_VectorMatrix):
    """Exact float64 cosine search backed by float32/int8 storage and fast candidate filtering."""

    _PREFIX = ""
    _TABLE = ""
    _DTYPE = np.float32

    def __init__(self, keys, rows, norms, packed=None, ivf=None):
        super().__init__(keys, rows)
        self.norms = norms
        inv = np.zeros(len(norms), dtype=np.float32)
        valid = norms > 0.0
        np.divide(1.0, norms, out=inv, where=valid, casting="unsafe")
        self.inv_norms_f32 = inv
        self.packed = packed
        self.ivf = ivf
        nonzero = norms[valid]
        if len(nonzero) == 0:
            self.safe_f32 = True
        else:
            self.safe_f32 = bool(
                self._DTYPE == np.int8 or (nonzero.min() >= 1e-15 and nonzero.max() <= 1e15)
            )

    @classmethod
    def read(cls, conn, dim: int, directory=None):
        count, = conn.execute(
            f"SELECT count(*) FROM {cls._TABLE} v JOIN documents d ON d.rowid = v.rowid"
        ).fetchone()
        keys = _allocate(directory, f"{cls._PREFIX}-rowids.npy", (count,), np.int64)
        rows = _allocate(directory, f"{cls._PREFIX}.npy", (count, dim), cls._DTYPE)
        norms = _allocate(directory, f"{cls._PREFIX}-norms.npy", (count,), np.float64)
        if count:
            budget = max(_MIN_WINDOW_BUDGET, workspace(conn))
            item_bytes = dim * np.dtype(cls._DTYPE).itemsize
            block = max(1, budget // (item_bytes * 2 + 16))
            cursor = conn.execute(
                f"SELECT d.rowid, v.embedding FROM {cls._TABLE} v "
                "JOIN documents d ON d.rowid = v.rowid ORDER BY d.id"
            )
            start = 0
            while batch := cursor.fetchmany(block):
                ids, blobs = zip(*batch)
                stop = start + len(batch)
                chunk = np.frombuffer(b"".join(blobs), dtype=cls._DTYPE).reshape(len(batch), dim)
                keys[start:stop] = ids
                rows[start:stop] = chunk
                norms[start:stop] = row_norms(chunk)
                start = stop
        packed, ivf = None, None
        if directory is not None and cls._PREFIX == "float":
            packed, ivf = _pack_float(rows, norms, directory, max(_MIN_WINDOW_BUDGET, workspace(conn)))
        return cls(keys, rows, norms, packed, ivf)

    @classmethod
    def open(cls, directory, _dim: int = 0):
        keys = _open_array(directory / f"{cls._PREFIX}-rowids.npy")
        rows = _open_array(directory / f"{cls._PREFIX}.npy")
        norms = _open_array(directory / f"{cls._PREFIX}-norms.npy")
        packed, ivf = None, None
        if cls._PREFIX == "float":
            ivf = IVFIndex.open(directory, _open_array)
            if ivf is None:
                scales_path = directory / "float-scales.npy"
                if scales_path.exists():
                    packed = (_open_array(directory / "float-i8.npy"), np.load(scales_path))
        return cls(keys, rows, norms, packed, ivf)

    def _exact_topk(self, candidates, q64, q_norm: float, k: int):
        exact = cosine_similarities(self.rows, self.norms, q64, q_norm, candidates)
        top = winners(exact, k)
        chosen = exact[top]
        valid = np.isfinite(chosen)
        top = top[valid]
        chosen = chosen[valid]
        pos = top if candidates is None else candidates[top]
        return self.keys[pos].tolist(), chosen.tolist()

    def _packed_search_one(self, q64, q_norm: float, q_unit, k: int):
        codes, scales = self.packed
        scaled = (q_unit * scales.astype(np.float64)).astype(np.float32)
        estimates = packed_scores(codes, scaled)[:len(self.rows)]
        top_idx = winners(estimates, k)
        tau = float(cosine_similarities(self.rows, self.norms, q64, q_norm, top_idx).min())
        # Exact top-k gives a true lower bound, so quantization error applies only on the candidate side.
        margin = 0.5 * np.abs(scaled).sum(dtype=np.float64) + (len(scaled) + 8) * _F32_EPS
        cutoff = np.nextafter(np.float32(tau - margin), np.float32(-np.inf))
        candidates = np.flatnonzero(estimates >= cutoff)
        return self._exact_topk(candidates, q64, q_norm, k)

    def _scan_one(self, q64, q_norm: float, q_unit, k: int, nprobe: "int | None" = None):
        if len(self.rows) <= k or not self.safe_f32:
            return self._exact_topk(None, q64, q_norm, k)
        if self.ivf is not None:
            if nprobe is not None:
                cands = self.ivf.candidates_approx_one(self.rows, self.norms, q64, q_norm, q_unit, k, nprobe)
            else:
                cands = self.ivf.candidates_exact_one(self.rows, self.norms, q64, q_norm, q_unit, k)
            return self._exact_topk(cands, q64, q_norm, k)
        if self.packed is not None:
            return self._packed_search_one(q64, q_norm, q_unit, k)
        approx = dot_rows_scaled(self.rows, self.inv_norms_f32, q_unit.astype(np.float32))
        top_idx = winners(approx, k)
        kth = approx[top_idx[-1]]
        if not np.isfinite(kth):
            candidates = np.flatnonzero(np.isfinite(approx))
        else:
            tol = (len(q_unit) + 8) * _F32_EPS
            cutoff = np.nextafter(np.float32(kth - tol), np.float32(-np.inf))
            candidates = np.flatnonzero(approx >= cutoff)
        return self._exact_topk(candidates, q64, q_norm, k)

    @staticmethod
    def _window_candidates(row_s, best_scores, k: int, tol: float):
        if len(best_scores) == k:
            thresh = np.float32(best_scores[-1])
        else:
            top_w = winners(row_s, min(k, len(row_s)))
            thresh = row_s[top_w[-1]]
        if not np.isfinite(thresh):
            return np.flatnonzero(np.isfinite(row_s))
        cutoff = np.nextafter(np.float32(thresh - tol), np.float32(-np.inf))
        return np.flatnonzero(row_s >= cutoff)

    def _batch_sgemms(self, prepared, k: int, budget: int):
        n, n_q, dim = len(self.rows), len(prepared), len(prepared[0][0])
        tol = (dim + 8) * _F32_EPS
        q_f32 = np.stack([q_unit.astype(np.float32) for _, _, q_unit in prepared])
        best_pos = [np.empty(0, dtype=np.intp) for _ in range(n_q)]
        best_scores = [np.empty(0, dtype=np.float64) for _ in range(n_q)]
        width = max(1, max(_MIN_WINDOW_BUDGET, budget) // (4 * n_q + dim * 4 + 16))
        for start in range(0, n, width):
            stop = min(n, start + width)
            rows_w = self.rows[start:stop]
            rows_f32 = rows_w if self._DTYPE == np.float32 else rows_w.astype(np.float32)
            inv_w = self.inv_norms_f32[start:stop]
            scores_w = (q_f32 @ rows_f32.T) * inv_w
            if not np.all(inv_w > 0.0):
                scores_w[:, inv_w == 0.0] = np.float32(-np.inf)
            for qi in range(n_q):
                local = self._window_candidates(scores_w[qi], best_scores[qi], k, tol)
                if len(local):
                    cands = start + local
                    q64, q_norm, _ = prepared[qi]
                    exact = cosine_similarities(self.rows, self.norms, q64, q_norm, cands)
                    best_pos[qi], best_scores[qi] = _merge_topk(
                        best_pos[qi], best_scores[qi], cands, exact, k
                    )
        return [(self.keys[p].tolist(), s.tolist()) for p, s in zip(best_pos, best_scores)]

    def _use_batch_sgemm(self, n_valid: int, k: int) -> bool:
        if n_valid <= 1 or not self.safe_f32 or len(self.rows) <= k:
            return False
        return self.packed is None or n_valid > 8

    def _prepare_valid_queries(self, query_blobs: list[bytes]):
        prepared = []
        valid_idx = []
        for i, blob in enumerate(query_blobs):
            item = _prepare_query(np.frombuffer(blob, dtype=self._DTYPE))
            if item is not None:
                valid_idx.append(i)
                prepared.append(item)
        return valid_idx, prepared

    def search(
        self,
        query_blobs: list[bytes],
        k: int,
        budget: int = _MIN_WINDOW_BUDGET,
        *,
        nprobe: "int | None" = None,
    ):
        results = [([], []) for _ in query_blobs]
        if k <= 0 or len(self.rows) == 0:
            return results
        valid_idx, prepared = self._prepare_valid_queries(query_blobs)
        if not valid_idx:
            return results
        if self.ivf is not None and self.safe_f32 and len(self.rows) > k and len(valid_idx) > 1:
            batch_res = self.ivf.search_batch(
                self.keys, self.rows, self.norms, prepared, k, max(_MIN_WINDOW_BUDGET, budget), nprobe=nprobe
            )
        elif self._use_batch_sgemm(len(valid_idx), k):
            batch_res = self._batch_sgemms(prepared, k, budget)
        else:
            batch_res = [self._scan_one(*item, k, nprobe=nprobe) for item in prepared]
        for i, res in zip(valid_idx, batch_res):
            results[i] = res
        return results

    def score_rowids(self, query_blob: bytes, rowids, k: int):
        if k <= 0:
            return [], []
        prepared = _prepare_query(np.frombuffer(query_blob, dtype=self._DTYPE))
        if prepared is None:
            return [], []
        q64, q_norm, _ = prepared
        positions = self.positions_for_rowids(rowids)
        if len(positions) == 0:
            return [], []
        return self._exact_topk(positions, q64, q_norm, k)


class Int8Matrix(_CosineMatrix):
    _PREFIX = "int8"
    _TABLE = "vec_documents_int8"
    _DTYPE = np.int8


class FloatMatrix(_CosineMatrix):
    _PREFIX = "float"
    _TABLE = "vec_documents_float"
    _DTYPE = np.float32


MATRIX_CLASSES = {
    "binary": BinaryMatrix,
    "int8": Int8Matrix,
    "float": FloatMatrix,
}
