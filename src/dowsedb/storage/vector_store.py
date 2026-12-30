"""Versioned memory-mapped vector sidecar store with in-memory delta overlay.

This module implements `VectorStore` and `DeltaMatrix`. Committed document
vectors are stored as versioned `.npy` and IVF generations in
`<cache>/vectors/`. Small live upserts are served through `DeltaMatrix`
without rebuilding the base sidecar until `optimize()` or the delta threshold.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..search.precision import PRECISIONS
from ..vector.matrix import MATRIX_CLASSES, BinaryMatrix
from . import sqlite as sqlite_store
from . import vectors as vector_storage

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

_MIN_DELTA_ROWS = 512
_MAX_DELTA_ROWS = 2048
_DELTA_RATIO_DIVISOR = 20
_STALE_TMP_SECONDS = 3600
_META_FILE = ".dowse_meta"


def _delta_limit(base_count: int) -> int:
    return min(_MAX_DELTA_ROWS, max(_MIN_DELTA_ROWS, base_count // _DELTA_RATIO_DIVISOR))


def _close_memmap(array, *, flush: bool = False) -> None:
    seen: set[int] = set()
    while array is not None and id(array) not in seen:
        seen.add(id(array))
        if isinstance(array, np.memmap):
            if flush:
                with suppress(OSError, ValueError, BufferError):
                    array.flush()
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                with suppress(OSError, ValueError, BufferError):
                    mapping.close()
            return
        array = getattr(array, "base", None)


def _close_matrix(matrix, *, flush: bool = False) -> None:
    if matrix is None:
        return
    if isinstance(matrix, DeltaMatrix):
        _close_matrix(matrix.base, flush=flush)
        return
    for attr in ("keys", "rows", "norms"):
        _close_memmap(getattr(matrix, attr, None), flush=flush)
    packed = getattr(matrix, "packed", None)
    if packed is not None:
        _close_memmap(packed[0], flush=flush)
    ivf = getattr(matrix, "ivf", None)
    if ivf is not None:
        for attr in ("packed", "block_positions", "block_lengths", "block_bounds"):
            _close_memmap(getattr(ivf, attr, None), flush=flush)


def _read_generation_meta(directory: Path) -> dict | None:
    meta_path = directory / _META_FILE
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _matches_generation(directory: Path, precision: str, dim: int, db_index_id: str) -> bool:
    meta = _read_generation_meta(directory)
    if not isinstance(meta, dict):
        return False
    return (
        meta.get("precision") == precision
        and meta.get("dim") == dim
        and meta.get("index_id", "") == db_index_id
        and (directory / f"{precision}.npy").is_file()
    )


def _generation_dir(root: Path, precision: str, version: int) -> Path:
    return root / f"{precision}-v{version}"


def _find_latest_generation(
    root: Path, precision: str, dim: int, db_index_id: str, max_version: int
) -> tuple[int, Path] | None:
    if not root.is_dir():
        return None
    prefix = f"{precision}-v"
    best: tuple[int, Path] | None = None
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        suffix = entry.name[len(prefix) :]
        if not suffix.isdigit():
            continue
        version = int(suffix)
        if version > max_version:
            continue
        if (best is None or version > best[0]) and _matches_generation(
            entry, precision, dim, db_index_id
        ):
            best = (version, entry)
    return best


def _prune_old_generations(root: Path, precision: str, keep_version: int) -> None:
    if not root.is_dir():
        return
    prefix = f"{precision}-v"
    tmp_prefix = f".tmp-{precision}-"
    now = time.time()
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if name.startswith(prefix):
            suffix = name[len(prefix) :]
            if suffix.isdigit() and int(suffix) != keep_version:
                shutil.rmtree(entry, ignore_errors=True)
        elif name.startswith(tmp_prefix):
            try:
                if now - entry.stat().st_mtime > _STALE_TMP_SECONDS:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                pass


def _read_delta_matrix(
    conn, precision: str, dim: int, rowids: list[int]
) -> tuple[object | None, dict[int, str]]:
    """Read a small subset of live vectors from SQLite into an in-memory matrix sorted by ``d.id``."""
    if not rowids:
        return None, {}
    table = f"vec_documents_{precision}"
    rows_raw: list[tuple[str, int, bytes]] = []
    for group in sqlite_store.chunks(rowids):
        placeholders = ",".join("?" for _ in group)
        fetched = conn.execute(
            f"SELECT d.id, d.rowid, v.embedding FROM {table} v "
            f"JOIN documents d ON d.rowid = v.rowid WHERE d.rowid IN ({placeholders})",
            group,
        ).fetchall()
        rows_raw.extend(fetched)
    if not rows_raw:
        return None, {}
    rows_raw.sort(key=lambda item: item[0])
    delta_doc_ids = {int(rowid): doc_id for doc_id, rowid, _ in rows_raw}
    keys = np.array([rowid for _, rowid, _ in rows_raw], dtype=np.int64)
    blobs = [blob for _, _, blob in rows_raw]
    if precision == "binary":
        byte_width = (dim + 7) // 8
        words = max(1, (byte_width + 7) // 8)
        raw = np.frombuffer(b"".join(blobs), dtype=np.uint8).reshape(len(rows_raw), byte_width)
        if byte_width == words * 8:
            rows_arr = raw.view(np.uint64).copy()
        else:
            padded = np.zeros((len(rows_raw), words * 8), dtype=np.uint8)
            padded[:, :byte_width] = raw
            rows_arr = padded.view(np.uint64)
        return BinaryMatrix(keys, rows_arr, byte_width), delta_doc_ids
    cls = MATRIX_CLASSES[precision]
    width = cls._storage_width(dim)
    rows_arr = np.frombuffer(b"".join(blobs), dtype=cls._DTYPE).reshape(len(rows_raw), width).copy()
    norms = cls._compute_norms(rows_arr)
    return cls(keys, rows_arr, norms), delta_doc_ids


def _merge_hits(
    base_hits: list[tuple[int, float | int]],
    delta_hits: list[tuple[int, float | int]],
    limit: int,
    lower_is_better: bool,
    base_doc_ids: dict[int, str],
    delta_doc_ids: dict[int, str],
) -> tuple[list[int], list[float | int]]:
    if not delta_hits:
        chosen = base_hits[:limit]
        return [r for r, _ in chosen], [s for _, s in chosen]
    if not base_hits:
        chosen = delta_hits[:limit]
        return [r for r, _ in chosen], [s for _, s in chosen]
    tied_scores = {score for _, score in base_hits} & {score for _, score in delta_hits}
    if not tied_scores:
        merged = [
            ((score if lower_is_better else -score), 0, idx, rowid, score)
            for idx, (rowid, score) in enumerate(base_hits)
        ]
        merged.extend(
            ((score if lower_is_better else -score), 1, idx, rowid, score)
            for idx, (rowid, score) in enumerate(delta_hits)
        )
        merged.sort()
        chosen = merged[:limit]
        return [rowid for _, _, _, rowid, _ in chosen], [score for _, _, _, _, score in chosen]
    keyed = []
    for idx, (rowid, score) in enumerate(base_hits):
        primary = score if lower_is_better else -score
        key = (
            (primary, 0, base_doc_ids[rowid], 0) if score in tied_scores else (primary, 1, "", idx)
        )
        keyed.append((key, rowid, score))
    for idx, (rowid, score) in enumerate(delta_hits):
        primary = score if lower_is_better else -score
        key = (
            (primary, 0, delta_doc_ids[rowid], 0) if score in tied_scores else (primary, 1, "", idx)
        )
        keyed.append((key, rowid, score))
    keyed.sort(key=lambda item: item[0])
    chosen = keyed[:limit]
    return [rowid for _, rowid, _ in chosen], [score for _, _, score in chosen]


class DeltaMatrix:
    """Immutable memory-mapped base matrix paired with an in-memory delta overlay.

    Over-fetches from the base matrix when overwritten rowids exist, merges
    base and delta hits, and breaks score ties by ascending external document
    ID.

    Attributes:
        base (Any): Immutable base vector matrix (memory-mapped or in-memory).
        delta (Any): Small in-memory matrix holding recently modified vectors,
            or `None`.
        excluded_rowids (set[int]): Document rowids superseded by `delta` or
            deleted from the base precision.
    """

    def __init__(
        self,
        base: Any,
        delta: Any,
        delta_doc_ids: dict[int, str],
        excluded_rowids: set[int],
        *,
        lower_is_better: bool,
        conn: Any,
    ) -> None:
        """Create a merged view over a base matrix and a live delta matrix.

        Args:
            base (Any): Base vector matrix.
            delta (Any): In-memory delta matrix, or `None`.
            delta_doc_ids (dict[int, str]): Mapping `{rowid: doc_id}` for delta
                rows.
            excluded_rowids (set[int]): Rowids excluded from `base`.
            lower_is_better (bool): `True` for binary Hamming distance, `False`
                for cosine similarity.
            conn (Any): Active SQLite or `libsql` connection used only when
                base and delta hits tie on score.
        """
        self.base = base
        self.delta = delta
        self._delta_doc_ids = delta_doc_ids
        self.excluded_rowids = excluded_rowids
        self._excluded_in_base = (
            len(base.positions_for_rowids(list(excluded_rowids)))
            if excluded_rowids and len(base.rows) > 0
            else 0
        )
        self._lower_is_better = lower_is_better
        self._conn = conn

    def search(
        self,
        query_blobs: list[bytes],
        k: int,
        budget: int = 0,
        *,
        nprobe: int | None = None,
    ) -> list[tuple[list[int], list[float | int]]]:
        """Search both base and delta matrices and return merged top-`k` hits.

        Args:
            query_blobs (list[bytes]): Encoded query vector BLOBs.
            k (int): Maximum number of hits per query.
            budget (int): Workspace memory budget in bytes.
            nprobe (int | None): Optional IVF cluster probe count forwarded to
                `base.search`.

        Returns:
            list[tuple[list[int], list[float | int]]]: Per-query
                `(rowids, scores)` pairs.
        """
        if k <= 0 or not query_blobs:
            return [([], []) for _ in query_blobs]
        base_len = len(self.base.rows)
        if base_len > 0:
            # Over-fetch by excluded_in_base so filtering overwritten rows never drops a true top-k hit.
            base_k = min(base_len, k + self._excluded_in_base)
            raw_base = self.base.search(query_blobs, base_k, budget, nprobe=nprobe)
            if self._excluded_in_base > 0:
                base_lists = [
                    [
                        (r, s)
                        for r, s in zip(rids, scores, strict=True)
                        if r not in self.excluded_rowids
                    ][:k]
                    for rids, scores in raw_base
                ]
            else:
                base_lists = [list(zip(rids, scores, strict=True)) for rids, scores in raw_base]
        else:
            base_lists = [[] for _ in query_blobs]

        if self.delta is not None and len(self.delta.rows) > 0:
            raw_delta = self.delta.search(query_blobs, k, budget)
            delta_lists = [list(zip(rids, scores, strict=True)) for rids, scores in raw_delta]
        else:
            delta_lists = [[] for _ in query_blobs]

        tied_base_rowids: list[int] = []
        for b_hits, d_hits in zip(base_lists, delta_lists, strict=True):
            if b_hits and d_hits:
                common = {s for _, s in b_hits} & {s for _, s in d_hits}
                if common:
                    tied_base_rowids.extend(r for r, s in b_hits if s in common)
        base_doc_ids = (
            sqlite_store.documents_for_rowids(self._conn, tied_base_rowids, include_documents=False)
            if tied_base_rowids
            else {}
        )
        return [
            _merge_hits(b_hits, d_hits, k, self._lower_is_better, base_doc_ids, self._delta_doc_ids)
            for b_hits, d_hits in zip(base_lists, delta_lists, strict=True)
        ]

    def score_rowids(
        self, query_blob: bytes, rowids: Sequence[int], k: int
    ) -> tuple[list[int], list[float | int]]:
        """Score a candidate subset of document rowids across base and delta.

        Args:
            query_blob (bytes): Encoded query vector BLOB.
            rowids (Sequence[int]): Candidate document rowids to evaluate.
            k (int): Maximum number of top hits to return.

        Returns:
            tuple[list[int], list[float | int]]: Ranked `(rowids, scores)` pair.
        """
        if k <= 0 or len(rowids) == 0:
            return [], []
        base_targets = [int(r) for r in rowids if int(r) not in self.excluded_rowids]
        delta_targets = [int(r) for r in rowids if int(r) in self.excluded_rowids]
        b_hits: list[tuple[int, float | int]] = []
        if base_targets and len(self.base.rows) > 0:
            b_rids, b_scores = self.base.score_rowids(query_blob, base_targets, k)
            b_hits = list(zip(b_rids, b_scores, strict=True))
        d_hits: list[tuple[int, float | int]] = []
        if delta_targets and self.delta is not None and len(self.delta.rows) > 0:
            d_rids, d_scores = self.delta.score_rowids(query_blob, delta_targets, k)
            d_hits = list(zip(d_rids, d_scores, strict=True))
        tied_base: list[int] = []
        if b_hits and d_hits:
            common = {s for _, s in b_hits} & {s for _, s in d_hits}
            if common:
                tied_base = [r for r, s in b_hits if s in common]
        base_doc_ids = (
            sqlite_store.documents_for_rowids(self._conn, tied_base, include_documents=False)
            if tied_base
            else {}
        )
        return _merge_hits(
            b_hits, d_hits, k, self._lower_is_better, base_doc_ids, self._delta_doc_ids
        )


@dataclass
class _CacheEntry:
    stamp: tuple[int, int]
    dim: int
    vector_version: int
    index_id: str
    base_version: int | None
    base_matrix: object
    matrix: object


class VectorStore:
    """Versioned memory-mapped vector sidecar manager with live delta overlays.

    Stores immutable per-precision generations under `<cache>/vectors/`,
    serves small post-build edits through `DeltaMatrix`, releases memory maps
    before replacing files, and falls back to in-memory matrices for read-only
    connections when sidecars are missing or stale.

    Attributes:
        ignored_changes (int): Count of non-vector SQLite row updates (such as
            `update_metadata`) excluded from cache invalidation stamps.
    """

    def __init__(self, directory: Path | None, *, readonly: bool = False) -> None:
        """Initialize a vector sidecar store.

        Args:
            directory (Path | None): Sidecar `vectors/` directory, or `None`
                for in-memory-only matrices.
            readonly (bool): Prevent writing or pruning sidecar files on disk.
        """
        self._dir = None if directory is None else directory.resolve()
        self._readonly = readonly
        self._entries: dict[str, _CacheEntry] = {}
        self.ignored_changes = 0

    def _stamp(self, conn) -> tuple[int, int]:
        data_version, changes = sqlite_store.connection_stamp(conn)
        return data_version, changes - self.ignored_changes

    def _build_generation(
        self, conn, precision: str, dim: int, version: int, db_index_id: str
    ) -> Path:
        assert self._dir is not None
        self._dir.mkdir(parents=True, exist_ok=True)
        target = _generation_dir(self._dir, precision, version)
        if _matches_generation(target, precision, dim, db_index_id):
            return target
        stage = self._dir / f".tmp-{precision}-v{version}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        stage.mkdir(parents=True, exist_ok=False)
        try:
            built = MATRIX_CLASSES[precision].read(conn, dim, stage)
            # Release write-mode memmaps before renaming so Windows never fails with sharing violations.
            _close_matrix(built, flush=True)
            del built
            meta = {"precision": precision, "dim": dim, "version": version, "index_id": db_index_id}
            (stage / _META_FILE).write_text(
                json.dumps(meta, separators=(",", ":")), encoding="utf-8"
            )
            try:
                stage.rename(target)
            except OSError:
                if _matches_generation(target, precision, dim, db_index_id):
                    shutil.rmtree(stage, ignore_errors=True)
                    return target
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                    stage.rename(target)
                else:
                    raise
            return target
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise

    def _replace_entry(self, precision: str, new_entry: _CacheEntry) -> object:
        old = self._entries.get(precision)
        self._entries[precision] = new_entry
        if old is not None and old.base_matrix is not new_entry.base_matrix:
            _close_matrix(old.base_matrix)
        return new_entry.matrix

    def get(self, conn: Any, precision: str, dim: int) -> Any:
        """Return an up-to-date vector matrix (or `DeltaMatrix`) for `precision`.

        Reuses cached handles when the connection stamp or `vector_version` is
        unchanged, wraps recent small writes in `DeltaMatrix`, or builds a new
        generation on writable stores (or an in-memory matrix on read-only
        stores).

        Args:
            conn (Any): Active SQLite or `libsql` connection.
            precision (str): Canonical vector precision name.
            dim (int): Expected vector component count.

        Returns:
            Any: Matrix instance implementing `search()` and `score_rowids()`.
        """
        stamp = self._stamp(conn)
        entry = self._entries.get(precision)
        if entry is not None and entry.stamp == stamp and entry.dim == dim:
            return entry.matrix

        if self._dir is None:
            matrix = MATRIX_CLASSES[precision].read(conn, dim)
            return self._replace_entry(
                precision, _CacheEntry(stamp, dim, -1, "", None, matrix, matrix)
            )

        current_ver = sqlite_store.vector_version(conn)
        db_id = sqlite_store.index_id(conn)
        if (
            entry is not None
            and entry.vector_version == current_ver
            and entry.index_id == db_id
            and entry.dim == dim
        ):
            entry.stamp = stamp
            return entry.matrix

        found = _find_latest_generation(self._dir, precision, dim, db_id, current_ver)
        if found is not None:
            disk_ver, disk_dir = found
            reuse_base = (
                entry is not None
                and entry.base_version == disk_ver
                and entry.index_id == db_id
                and entry.dim == dim
                and entry.base_matrix is not None
            )
            if reuse_base:
                base = entry.base_matrix
            else:
                try:
                    base = MATRIX_CLASSES[precision].open(disk_dir, dim)
                except (OSError, ValueError):
                    base = None
            if base is not None:
                if disk_ver == current_ver:
                    return self._replace_entry(
                        precision, _CacheEntry(stamp, dim, current_ver, db_id, disk_ver, base, base)
                    )
                base_count = len(base.rows)
                if base_count > 0 or self._readonly:
                    dirty = sqlite_store.vector_delta_rowids(
                        conn, disk_ver, current_ver, _delta_limit(base_count)
                    )
                    if dirty is not None:
                        delta, delta_ids = _read_delta_matrix(conn, precision, dim, dirty)
                        wrapped = DeltaMatrix(
                            base,
                            delta,
                            delta_ids,
                            set(dirty),
                            lower_is_better=(precision == "binary"),
                            conn=conn,
                        )
                        return self._replace_entry(
                            precision,
                            _CacheEntry(stamp, dim, current_ver, db_id, disk_ver, base, wrapped),
                        )
                if not reuse_base:
                    _close_matrix(base)

        if self._readonly:
            matrix = MATRIX_CLASSES[precision].read(conn, dim)
            return self._replace_entry(
                precision, _CacheEntry(stamp, dim, current_ver, db_id, None, matrix, matrix)
            )

        if (
            entry is not None
            and entry.base_version == current_ver
            and (entry.index_id != db_id or entry.dim != dim)
        ):
            self._entries.pop(precision, None)
            _close_matrix(entry.base_matrix)
        target = self._build_generation(conn, precision, dim, current_ver, db_id)
        base = MATRIX_CLASSES[precision].open(target, dim)
        result = self._replace_entry(
            precision, _CacheEntry(stamp, dim, current_ver, db_id, current_ver, base, base)
        )
        _prune_old_generations(self._dir, precision, current_ver)
        return result

    def optimize(self, conn: Any) -> None:
        """Compact all stored document vector precisions and prune old generations.

        Args:
            conn (Any): Writable SQLite or `libsql` connection.

        Raises:
            sqlite3.OperationalError: If this store was opened with
                `readonly=True`.
        """
        if self._readonly:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        if self._dir is None:
            return
        current_ver = sqlite_store.vector_version(conn)
        db_id = sqlite_store.index_id(conn)
        stamp = self._stamp(conn)
        for precision in PRECISIONS:
            dim = vector_storage.vector_dimension(conn, f"vec_documents_{precision}")
            if dim is None:
                continue
            entry = self._entries.get(precision)
            if (
                entry is not None
                and entry.base_version == current_ver
                and (entry.index_id != db_id or entry.dim != dim)
            ):
                self._entries.pop(precision, None)
                _close_matrix(entry.base_matrix)
                entry = None
            target = self._build_generation(conn, precision, dim, current_ver, db_id)
            if (
                entry is not None
                and entry.base_version == current_ver
                and entry.index_id == db_id
                and entry.dim == dim
            ):
                base = entry.base_matrix
            else:
                base = MATRIX_CLASSES[precision].open(target, dim)
            self._replace_entry(
                precision, _CacheEntry(stamp, dim, current_ver, db_id, current_ver, base, base)
            )
            _prune_old_generations(self._dir, precision, current_ver)

    def clear(self) -> None:
        """Drop all cached matrix entries and close their memory maps."""
        entries = list(self._entries.values())
        self._entries.clear()
        for entry in entries:
            _close_matrix(entry.base_matrix)

    def close(self) -> None:
        """Release all cached matrices and open memory-mapped files."""
        self.clear()
