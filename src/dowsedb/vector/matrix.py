"""Exact binary, int4, int8, int16, and float vector search over matrices.

This module defines the per-precision matrix classes (`BinaryMatrix`,
`Int4Matrix`, `Int8Matrix`, `Int16Matrix`, and `FloatMatrix`) used by
`dowsedb.storage.vector_store.VectorStore` to read from SQLite, persist or
memory-map `.npy`/IVF sidecars, and run single, batched, and candidate-subset
vector searches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .int4 import (
    cosine_int4_similarities,
    dot_int4_scaled,
    int4_row_norms,
    unpack_int4_rows_f32,
    unpack_int4_vector,
)
from .ivf import IVF_MIN_DOCS, IVFIndex
from .kernels import (
    PACKED_ROWS,
    cosine_similarities,
    dot_rows_scaled,
    hamming_batch,
    hamming_selected,
    packed_scores,
    row_norms,
    winners,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from typing import Self

_MIN_WINDOW_BUDGET = 16 * 1024 * 1024
_F32_EPS = np.finfo(np.float32).eps


def workspace(conn: Any) -> int:
    """Estimate a safe memory window in bytes from SQLite's `PRAGMA cache_size`.

    Args:
        conn (Any): Active SQLite or `libsql` connection.

    Returns:
        int: Workspace byte budget derived from `cache_size` and `page_size`.
    """
    (pages,) = conn.execute("PRAGMA cache_size").fetchone()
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


def _pack_cosine(rows, norms, directory, budget, prefix: str):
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
        return None, IVFIndex.build(rows, norms, peaks, directory, budget, prefix=prefix)

    scales = np.maximum((peaks / 127.0).astype(np.float32), np.finfo(np.float32).tiny)
    scales64 = scales.astype(np.float64)
    blocks = (count + PACKED_ROWS - 1) // PACKED_ROWS
    packed = np.lib.format.open_memmap(
        directory / f"{prefix}-i8.npy", mode="w+", dtype=np.int8, shape=(blocks, dim, PACKED_ROWS)
    )
    for start in range(0, count, width):
        stop = min(count, start + width)
        unit = rows[start:stop].astype(np.float64) / norms[start:stop, None]
        dest = packed[start // PACKED_ROWS : (start + width) // PACKED_ROWS]
        codes = np.zeros((len(dest), PACKED_ROWS, dim), dtype=np.int8)
        quant = np.clip(np.rint(unit / scales64), -127.0, 127.0).astype(np.int8)
        codes.reshape(-1, dim)[: stop - start] = quant
        dest[:] = codes.swapaxes(1, 2)
    np.save(directory / f"{prefix}-scales.npy", scales)
    return (packed, scales), None


def _prepare_query(query_array):
    query_f64 = np.asarray(query_array, dtype=np.float64)
    norm = float(np.sqrt(np.dot(query_f64, query_f64)))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    return query_f64, norm, query_f64 / norm


def _merge_topk(prev_positions, prev_scores, candidate_positions, candidate_scores, limit):
    valid = np.isfinite(candidate_scores)
    if not valid.any():
        return prev_positions, prev_scores
    positions = (
        np.concatenate((prev_positions, candidate_positions[valid]))
        if len(prev_positions)
        else candidate_positions[valid]
    )
    scores = (
        np.concatenate((prev_scores, candidate_scores[valid]))
        if len(prev_scores)
        else candidate_scores[valid]
    )
    order = np.lexsort((positions, -scores))[:limit]
    return positions[order], scores[order]


class _VectorMatrix:
    """Base matrix storing document rowids in ascending document-ID order."""

    def __init__(self, keys, rows):
        self.keys = keys
        self.rows = rows
        self._rowid_index = None

    def positions_for_rowids(self, rowids: Sequence[int]) -> np.ndarray:
        """Map document `rowids` to unique ascending row positions in this matrix.

        Ascending row positions preserve deterministic tie-breaking by
        ascending external document ID.

        Args:
            rowids (Sequence[int]): Document rowids to locate.

        Returns:
            numpy.ndarray: Sorted unique `intp` row positions present in
                `self.keys`.
        """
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
    """Exact Hamming search over 64-bit padded binary document vectors.

    Attributes:
        keys (numpy.ndarray): 1-D `int64` document rowids ordered by ascending
            document ID.
        rows (numpy.ndarray): 2-D `uint64` packed bit matrix `(N, words)`.
        byte_width (int): Unpadded byte length per binary vector.
        words (int): Number of 64-bit words per row.
    """

    def __init__(self, keys: np.ndarray, rows: np.ndarray, byte_width: int) -> None:
        """Initialize a `BinaryMatrix` from rowid keys and packed bit rows.

        Args:
            keys (numpy.ndarray): 1-D `int64` document rowids.
            rows (numpy.ndarray): 2-D `uint64` bit matrix of shape `(N, words)`.
            byte_width (int): Unpadded byte width `(dim + 7) // 8`.
        """
        super().__init__(keys, rows)
        self.byte_width = byte_width
        self.words = rows.shape[1]

    @classmethod
    def read(cls, conn: Any, dim: int, directory: Path | None = None) -> BinaryMatrix:
        """Load `vec_documents_binary` from SQLite into memory or `.npy` files.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            dim (int): Vector component count.
            directory (Path | None): Optional sidecar directory for `.npy`
                persistence, or `None` for in-memory arrays.

        Returns:
            BinaryMatrix: Loaded binary search matrix ordered by ascending
                document ID.
        """
        byte_width = (dim + 7) // 8
        words = max(1, (byte_width + 7) // 8)
        (count,) = conn.execute(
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
                ids, blobs = zip(*batch, strict=True)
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
    def open(cls, directory: Path, dim: int) -> BinaryMatrix:
        """Open a persisted `BinaryMatrix` from `directory` via memory maps.

        Args:
            directory (Path): Sidecar directory holding `binary-rowids.npy` and
                `binary.npy`.
            dim (int): Vector component count.

        Returns:
            BinaryMatrix: Memory-mapped binary matrix.

        Raises:
            OSError: If required `.npy` files are missing or unreadable.
            ValueError: If an `.npy` file is malformed.
        """
        keys = _open_array(directory / "binary-rowids.npy")
        rows = _open_array(directory / "binary.npy")
        return cls(keys, rows, (dim + 7) // 8)

    def _query_words(self, blob: bytes) -> np.ndarray:
        padded = np.zeros(self.words * 8, dtype=np.uint8)
        padded[: self.byte_width] = np.frombuffer(blob, dtype=np.uint8)
        return padded.view(np.uint64)

    def search(
        self,
        query_blobs: list[bytes],
        k: int,
        _budget: int = 0,
        *,
        nprobe: int | None = None,  # noqa: ARG002 - accepted for matrix interface parity
    ) -> list[tuple[list[int], list[int]]]:
        """Find the exact `k` smallest Hamming distances for each query BLOB.

        Args:
            query_blobs (list[bytes]): Packed binary query BLOBs.
            k (int): Maximum number of hits per query.
            _budget (int): Unused workspace byte budget for interface parity.
            nprobe (int | None): Unused IVF parameter for interface parity.

        Returns:
            list[tuple[list[int], list[int]]]: Per-query `(rowids, distances)`
                pairs ranked by ascending Hamming distance.
        """
        if k <= 0 or len(self.rows) == 0 or not query_blobs:
            return [([], []) for _ in query_blobs]
        q_words = np.stack([self._query_words(blob) for blob in query_blobs])
        pos_mat, dist_mat = hamming_batch(self.rows, q_words, k)
        return [
            (self.keys[pos_mat[i]].tolist(), dist_mat[i].tolist()) for i in range(len(query_blobs))
        ]

    def score_rowids(
        self, query_blob: bytes, rowids: Sequence[int], k: int
    ) -> tuple[list[int], list[int]]:
        """Score a candidate subset of document rowids by Hamming distance.

        Args:
            query_blob (bytes): Packed binary query BLOB.
            rowids (Sequence[int]): Candidate document rowids to evaluate.
            k (int): Maximum number of top hits to return.

        Returns:
            tuple[list[int], list[int]]: Ranked `(rowids, distances)` pair.
        """
        if k <= 0:
            return [], []
        positions = self.positions_for_rowids(rowids)
        if len(positions) == 0:
            return [], []
        dists = hamming_selected(self.rows, self._query_words(query_blob), positions)
        top = winners(-dists.astype(np.float64), k)
        return self.keys[positions[top]].tolist(), dists[top].tolist()


class _CosineMatrix(_VectorMatrix):
    """Exact float64 cosine search backed by float32/int16/int8/int4 storage and fast candidate filtering."""

    _PREFIX = ""
    _TABLE = ""
    _DTYPE = np.float32
    _PACK_SIDECAR = False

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
                self._DTYPE in (np.uint8, np.int8, np.int16)
                or (nonzero.min() >= 1e-15 and nonzero.max() <= 1e15)
            )

    @classmethod
    def _storage_width(cls, dim: int) -> int:
        return dim

    @classmethod
    def _compute_norms(cls, rows):
        return row_norms(rows)

    def _dot_scaled(self, query_f32):
        return dot_rows_scaled(self.rows, self.inv_norms_f32, query_f32)

    def _cosine_sims(self, query_f64, query_norm: float, positions):
        return cosine_similarities(self.rows, self.norms, query_f64, query_norm, positions)

    def _decode_query(self, blob: bytes):
        return np.frombuffer(blob, dtype=self._DTYPE)

    def _window_f32(self, window_rows):
        return window_rows if self._DTYPE is np.float32 else window_rows.astype(np.float32)

    @classmethod
    def read(cls, conn: Any, dim: int, directory: Path | None = None) -> Self:
        """Load this precision's document vectors from SQLite into memory or `.npy` files.

        For `Int16Matrix` and `FloatMatrix` with a `directory`, also builds
        transposed `int8` SIMD blocks or an `IVFIndex` when `N >= IVF_MIN_DOCS`.

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            dim (int): Vector component count.
            directory (Path | None): Optional sidecar directory for persistence.

        Returns:
            Self: Loaded cosine search matrix ordered by ascending document ID.
        """
        (count,) = conn.execute(
            f"SELECT count(*) FROM {cls._TABLE} v JOIN documents d ON d.rowid = v.rowid"
        ).fetchone()
        width = cls._storage_width(dim)
        keys = _allocate(directory, f"{cls._PREFIX}-rowids.npy", (count,), np.int64)
        rows = _allocate(directory, f"{cls._PREFIX}.npy", (count, width), cls._DTYPE)
        norms = _allocate(directory, f"{cls._PREFIX}-norms.npy", (count,), np.float64)
        if count:
            budget = max(_MIN_WINDOW_BUDGET, workspace(conn))
            item_bytes = width * np.dtype(cls._DTYPE).itemsize
            block = max(1, budget // (item_bytes * 2 + 16))
            cursor = conn.execute(
                f"SELECT d.rowid, v.embedding FROM {cls._TABLE} v "
                "JOIN documents d ON d.rowid = v.rowid ORDER BY d.id"
            )
            start = 0
            while batch := cursor.fetchmany(block):
                ids, blobs = zip(*batch, strict=True)
                stop = start + len(batch)
                chunk = np.frombuffer(b"".join(blobs), dtype=cls._DTYPE).reshape(len(batch), width)
                keys[start:stop] = ids
                rows[start:stop] = chunk
                norms[start:stop] = cls._compute_norms(chunk)
                start = stop
        packed, ivf = None, None
        if directory is not None and cls._PACK_SIDECAR:
            packed, ivf = _pack_cosine(
                rows, norms, directory, max(_MIN_WINDOW_BUDGET, workspace(conn)), cls._PREFIX
            )
        return cls(keys, rows, norms, packed, ivf)

    @classmethod
    def open(cls, directory: Path, _dim: int = 0) -> Self:
        """Open a persisted cosine matrix (and packed/IVF sidecars) from `directory`.

        Args:
            directory (Path): Sidecar directory holding `<prefix>*.npy` files.
            _dim (int): Unused dimension argument for interface parity.

        Returns:
            Self: Memory-mapped cosine search matrix.

        Raises:
            OSError: If required `.npy` files are missing or unreadable.
            ValueError: If an `.npy` file is malformed.
        """
        keys = _open_array(directory / f"{cls._PREFIX}-rowids.npy")
        rows = _open_array(directory / f"{cls._PREFIX}.npy")
        norms = _open_array(directory / f"{cls._PREFIX}-norms.npy")
        packed, ivf = None, None
        if cls._PACK_SIDECAR:
            ivf = IVFIndex.open(directory, _open_array, prefix=cls._PREFIX)
            if ivf is None:
                scales_path = directory / f"{cls._PREFIX}-scales.npy"
                if scales_path.exists():
                    packed = (
                        _open_array(directory / f"{cls._PREFIX}-i8.npy"),
                        np.load(scales_path),
                    )
        return cls(keys, rows, norms, packed, ivf)

    def _exact_topk(self, candidates, query_f64, query_norm: float, limit: int):
        exact_scores = self._cosine_sims(query_f64, query_norm, candidates)
        top_indices = winners(exact_scores, limit)
        chosen_scores = exact_scores[top_indices]
        valid = np.isfinite(chosen_scores)
        top_indices = top_indices[valid]
        chosen_scores = chosen_scores[valid]
        positions = top_indices if candidates is None else candidates[top_indices]
        return self.keys[positions].tolist(), chosen_scores.tolist()

    def _packed_search_one(self, query_f64, query_norm: float, unit_query, limit: int):
        packed_blocks, scales = self.packed
        scaled_query = (unit_query * scales.astype(np.float64)).astype(np.float32)
        estimates = packed_scores(packed_blocks, scaled_query)[: len(self.rows)]
        top_indices = winners(estimates, limit)
        lower_bound = float(
            cosine_similarities(self.rows, self.norms, query_f64, query_norm, top_indices).min()
        )
        # Exact top-k gives a true lower bound, so quantization error applies only on the candidate side.
        error_margin = (
            0.5 * np.abs(scaled_query).sum(dtype=np.float64) + (len(scaled_query) + 8) * _F32_EPS
        )
        cutoff = np.nextafter(np.float32(lower_bound - error_margin), np.float32(-np.inf))
        candidates = np.flatnonzero(estimates >= cutoff)
        return self._exact_topk(candidates, query_f64, query_norm, limit)

    def _scan_one(
        self, query_f64, query_norm: float, unit_query, limit: int, nprobe: int | None = None
    ):
        if len(self.rows) <= limit or not self.safe_f32:
            return self._exact_topk(None, query_f64, query_norm, limit)
        if self.ivf is not None:
            if nprobe is not None:
                candidates = self.ivf.candidates_approx_one(
                    self.rows, self.norms, query_f64, query_norm, unit_query, limit, nprobe
                )
            else:
                candidates = self.ivf.candidates_exact_one(
                    self.rows, self.norms, query_f64, query_norm, unit_query, limit
                )
            return self._exact_topk(candidates, query_f64, query_norm, limit)
        if self.packed is not None:
            return self._packed_search_one(query_f64, query_norm, unit_query, limit)
        approx_scores = self._dot_scaled(unit_query.astype(np.float32))
        top_indices = winners(approx_scores, limit)
        kth_score = approx_scores[top_indices[-1]]
        if not np.isfinite(kth_score):
            candidates = np.flatnonzero(np.isfinite(approx_scores))
        else:
            tolerance = (len(unit_query) + 8) * _F32_EPS
            cutoff = np.nextafter(np.float32(kth_score - tolerance), np.float32(-np.inf))
            candidates = np.flatnonzero(approx_scores >= cutoff)
        return self._exact_topk(candidates, query_f64, query_norm, limit)

    @staticmethod
    def _window_candidates(window_scores, best_scores, limit: int, tolerance: float):
        if len(best_scores) == limit:
            threshold = np.float32(best_scores[-1])
        else:
            top_window = winners(window_scores, min(limit, len(window_scores)))
            threshold = window_scores[top_window[-1]]
        if not np.isfinite(threshold):
            return np.flatnonzero(np.isfinite(window_scores))
        cutoff = np.nextafter(np.float32(threshold - tolerance), np.float32(-np.inf))
        return np.flatnonzero(window_scores >= cutoff)

    def _batch_sgemms(self, prepared_queries, limit: int, budget: int):
        row_count = len(self.rows)
        query_count = len(prepared_queries)
        dimension_count = len(prepared_queries[0][0])
        tolerance = (dimension_count + 8) * _F32_EPS
        queries_f32 = np.stack(
            [unit_query.astype(np.float32) for _, _, unit_query in prepared_queries]
        )
        best_positions = [np.empty(0, dtype=np.intp) for _ in range(query_count)]
        best_scores = [np.empty(0, dtype=np.float64) for _ in range(query_count)]
        window_width = max(
            1, max(_MIN_WINDOW_BUDGET, budget) // (4 * query_count + dimension_count * 4 + 16)
        )
        for start in range(0, row_count, window_width):
            stop = min(row_count, start + window_width)
            window_rows = self.rows[start:stop]
            window_f32 = self._window_f32(window_rows)
            window_inv_norms = self.inv_norms_f32[start:stop]
            window_scores = (queries_f32 @ window_f32.T) * window_inv_norms
            if not np.all(window_inv_norms > 0.0):
                window_scores[:, window_inv_norms == 0.0] = np.float32(-np.inf)
            for query_index in range(query_count):
                local_hits = self._window_candidates(
                    window_scores[query_index], best_scores[query_index], limit, tolerance
                )
                if len(local_hits):
                    candidates = start + local_hits
                    query_f64, query_norm, _ = prepared_queries[query_index]
                    exact_scores = self._cosine_sims(query_f64, query_norm, candidates)
                    best_positions[query_index], best_scores[query_index] = _merge_topk(
                        best_positions[query_index],
                        best_scores[query_index],
                        candidates,
                        exact_scores,
                        limit,
                    )
        return [
            (self.keys[pos].tolist(), sc.tolist())
            for pos, sc in zip(best_positions, best_scores, strict=True)
        ]

    def _use_batch_sgemm(self, n_valid: int, k: int) -> bool:
        if n_valid <= 1 or not self.safe_f32 or len(self.rows) <= k:
            return False
        return self.packed is None or n_valid > 8

    def _prepare_valid_queries(self, query_blobs: list[bytes]):
        prepared = []
        valid_idx = []
        for i, blob in enumerate(query_blobs):
            item = _prepare_query(self._decode_query(blob))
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
        nprobe: int | None = None,
    ) -> list[tuple[list[int], list[float]]]:
        """Find the top-`k` highest cosine similarities for each query BLOB.

        Exact by default. When an `IVFIndex` is attached and `nprobe` is set,
        probes the `nprobe` closest clusters instead of scanning all blocks.

        Args:
            query_blobs (list[bytes]): Query vector BLOBs matching this matrix's
                precision.
            k (int): Maximum number of hits per query.
            budget (int): Workspace memory budget in bytes for batched scans.
            nprobe (int | None): Optional positive IVF cluster probe count.

        Returns:
            list[tuple[list[int], list[float]]]: Per-query `(rowids, scores)`
                pairs ranked by descending cosine similarity.
        """
        results = [([], []) for _ in query_blobs]
        if k <= 0 or len(self.rows) == 0:
            return results
        valid_idx, prepared = self._prepare_valid_queries(query_blobs)
        if not valid_idx:
            return results
        if self.ivf is not None and self.safe_f32 and len(self.rows) > k and len(valid_idx) > 1:
            batch_res = self.ivf.search_batch(
                self.keys,
                self.rows,
                self.norms,
                prepared,
                k,
                max(_MIN_WINDOW_BUDGET, budget),
                nprobe=nprobe,
            )
        elif self._use_batch_sgemm(len(valid_idx), k):
            batch_res = self._batch_sgemms(prepared, k, budget)
        else:
            batch_res = [self._scan_one(*item, k, nprobe=nprobe) for item in prepared]
        for i, res in zip(valid_idx, batch_res, strict=True):
            results[i] = res
        return results

    def score_rowids(
        self, query_blob: bytes, rowids: Sequence[int], k: int
    ) -> tuple[list[int], list[float]]:
        """Score a candidate subset of document rowids by exact `float64` cosine.

        Args:
            query_blob (bytes): Query vector BLOB matching this matrix's
                precision.
            rowids (Sequence[int]): Candidate document rowids to evaluate.
            k (int): Maximum number of top hits to return.

        Returns:
            tuple[list[int], list[float]]: Ranked `(rowids, scores)` pair.
        """
        if k <= 0:
            return [], []
        prepared = _prepare_query(self._decode_query(query_blob))
        if prepared is None:
            return [], []
        q64, q_norm, _ = prepared
        positions = self.positions_for_rowids(rowids)
        if len(positions) == 0:
            return [], []
        return self._exact_topk(positions, q64, q_norm, k)


class Int4Matrix(_CosineMatrix):
    """Exact cosine search over packed signed 4-bit (`int4`) document vectors."""

    _PREFIX = "int4"
    _TABLE = "vec_documents_int4"
    _DTYPE = np.uint8

    @classmethod
    def _storage_width(cls, dim: int) -> int:
        return (dim + 1) // 2

    @classmethod
    def _compute_norms(cls, rows):
        return int4_row_norms(rows)

    def _dot_scaled(self, query_f32):
        return dot_int4_scaled(self.rows, self.inv_norms_f32, query_f32)

    def _cosine_sims(self, query_f64, query_norm: float, positions):
        return cosine_int4_similarities(self.rows, self.norms, query_f64, query_norm, positions)

    def _decode_query(self, blob: bytes):
        return unpack_int4_vector(np.frombuffer(blob, dtype=np.uint8))

    def _window_f32(self, window_rows):
        return unpack_int4_rows_f32(window_rows)


class Int8Matrix(_CosineMatrix):
    """Exact cosine search over signed 8-bit (`int8`) document vectors."""

    _PREFIX = "int8"
    _TABLE = "vec_documents_int8"
    _DTYPE = np.int8


class Int16Matrix(_CosineMatrix):
    """Exact and IVF-accelerated cosine search over signed `int16` vectors."""

    _PREFIX = "int16"
    _TABLE = "vec_documents_int16"
    _DTYPE = np.int16
    _PACK_SIDECAR = True


class FloatMatrix(_CosineMatrix):
    """Exact and IVF-accelerated cosine search over `float32` document vectors."""

    _PREFIX = "float"
    _TABLE = "vec_documents_float"
    _DTYPE = np.float32
    _PACK_SIDECAR = True


MATRIX_CLASSES: dict[
    str, type[BinaryMatrix | Int4Matrix | Int8Matrix | Int16Matrix | FloatMatrix]
] = {
    "binary": BinaryMatrix,
    "int4": Int4Matrix,
    "int8": Int8Matrix,
    "int16": Int16Matrix,
    "float": FloatMatrix,
}
"""Registry mapping each canonical precision name to its matrix class."""
