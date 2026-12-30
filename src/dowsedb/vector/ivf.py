"""High-level `IVFIndex` orchestration over clustered 8-bit packed vector sidecars.

`IVFIndex` wraps spherical e-means cluster centroids, spherical-cap block
bounds, and 64-lane packed `int8` blocks to accelerate both exact cosine search
and approximate `nprobe` search on `int16` and `float` matrices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .ivf_build import IVF_MIN_DOCS, build_ivf_files
from .ivf_search import (
    approx_search_batch_parallel,
    approx_search_one_serial,
    centroid_similarities,
    gather_cluster_blocks,
    refine_batch_hits_parallel,
    refine_batch_hits_serial,
    seed_and_build_mask,
    seed_batch_masks_parallel,
    seed_batch_masks_serial,
    select_approx_candidates,
)
from .packed import (
    collect_hit_candidates,
    packed_batch_hit_blocks,
    packed_hit_blocks,
    score_selected_blocks,
)
from .parallel import parallel_enabled

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

__all__ = ["IVF_MIN_DOCS", "IVFIndex"]

_F32_EPS = float(np.finfo(np.float32).eps)
_MIN_BATCH_BUDGET = 16 * 1024 * 1024
_QUERY_TILE_BYTES = 128 * 1024


class IVFIndex:
    """Clustered 8-bit packed vector index supporting exact pruning and `nprobe`.

    Attributes:
        packed (numpy.ndarray): 3-D `int8` packed SIMD blocks `(B, dim, 64)`.
        scales (numpy.ndarray): 1-D `float32` per-dimension quantization scales.
        scales_f64 (numpy.ndarray): 1-D `float64` copy of `scales`.
        block_positions (numpy.ndarray): 2-D `int32` original row indices
            `(B, 64)`.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        centroids (numpy.ndarray): 2-D `float32` spherical e-means centroids
            `(C, dim)`.
        centroid_norms (numpy.ndarray): 1-D `float64` centroid L2 norms.
        cluster_block_offsets (numpy.ndarray): 1-D `int64` CSR block offsets
            `(C + 1,)`.
        block_bounds (numpy.ndarray): 2-D `float32` `(cos, sin)` spherical-cap
            bounds `(B, 2)`.
        cluster_count (int): Number of non-empty clusters `C`.
    """

    def __init__(
        self,
        packed_blocks: np.ndarray,
        scales: np.ndarray,
        block_positions: np.ndarray,
        block_lengths: np.ndarray,
        centroids: np.ndarray,
        cluster_block_offsets: np.ndarray,
        block_bounds: np.ndarray,
    ) -> None:
        """Create an `IVFIndex` from packed cluster arrays.

        Args:
            packed_blocks (numpy.ndarray): 3-D `int8` packed SIMD blocks.
            scales (numpy.ndarray): 1-D `float32` per-dimension scales.
            block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
            block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts.
            centroids (numpy.ndarray): 2-D `float32` cluster centroids.
            cluster_block_offsets (numpy.ndarray): 1-D `int64` CSR block offsets.
            block_bounds (numpy.ndarray): 2-D `float32` spherical-cap bounds.
        """
        self.packed = packed_blocks
        self.scales = scales
        self.scales_f64 = scales.astype(np.float64)
        self.block_positions = block_positions
        self.block_lengths = block_lengths
        self.centroids = centroids
        self.centroid_norms = np.linalg.norm(centroids.astype(np.float64), axis=1)
        self.cluster_block_offsets = cluster_block_offsets
        self.block_bounds = block_bounds
        self.cluster_count = len(centroids)

    @classmethod
    def build(
        cls,
        rows: np.ndarray,
        norms: np.ndarray,
        coordinate_peaks: np.ndarray,
        directory: Path,
        memory_budget: int,
        prefix: str = "float",
    ) -> IVFIndex:
        """Train spherical e-means clusters and persist IVF files in `directory`.

        Args:
            rows (numpy.ndarray): 2-D document vector matrix `(N, dim)`.
            norms (numpy.ndarray): 1-D positive `float64` L2 row norms.
            coordinate_peaks (numpy.ndarray): 1-D `float64` per-dimension
                maximum absolute unit-vector values.
            directory (Path): Destination sidecar directory.
            memory_budget (int): Workspace memory budget in bytes.
            prefix (str): Filename prefix (`"int16"` or `"float"`).

        Returns:
            IVFIndex: Newly built `IVFIndex` backed by memory-mapped files.
        """
        return cls(
            *build_ivf_files(rows, norms, coordinate_peaks, directory, memory_budget, prefix=prefix)
        )

    @classmethod
    def open(
        cls, directory: Path, open_array: Callable[[Path], np.ndarray], prefix: str = "float"
    ) -> IVFIndex | None:
        """Open an existing on-disk `IVFIndex` from `directory`, or return `None`.

        Args:
            directory (Path): Sidecar directory containing IVF `.npy` files.
            open_array (Callable[[Path], numpy.ndarray]): Loader opening large
                arrays (typically read-only `numpy.load(..., mmap_mode="r")`).
            prefix (str): Filename prefix (`"int16"` or `"float"`).

        Returns:
            IVFIndex | None: Loaded `IVFIndex`, or `None` when no centroid file
                exists for `prefix`.
        """
        if not (directory / f"{prefix}-centroids.npy").exists():
            return None
        return cls(
            packed_blocks=open_array(directory / f"{prefix}-i8.npy"),
            scales=np.load(directory / f"{prefix}-scales.npy"),
            block_positions=open_array(directory / f"{prefix}-pos.npy"),
            block_lengths=open_array(directory / f"{prefix}-blen.npy"),
            centroids=np.load(directory / f"{prefix}-centroids.npy"),
            cluster_block_offsets=np.load(directory / f"{prefix}-clusters.npy"),
            block_bounds=open_array(directory / f"{prefix}-bounds.npy"),
        )

    def _scale_query(self, unit_query: np.ndarray) -> tuple[np.ndarray, float]:
        scaled_query = (unit_query * self.scales_f64).astype(np.float32)
        error_margin = (
            0.5 * float(np.abs(scaled_query).sum(dtype=np.float64))
            + (len(scaled_query) + 8) * _F32_EPS
        )
        return scaled_query, error_margin

    def candidates_exact_one(
        self,
        rows: np.ndarray,
        norms: np.ndarray,
        query_f64: np.ndarray,
        query_norm: float,
        unit_query: np.ndarray,
        limit: int,
    ) -> np.ndarray:
        """Return candidate row positions guaranteed to contain the exact top-`limit`.

        Uses spherical-cap upper bounds and quantized block error margins to
        prune unreachable blocks without losing exact cosine accuracy.

        Args:
            rows (numpy.ndarray): 2-D base document vectors.
            norms (numpy.ndarray): 1-D `float64` base row norms.
            query_f64 (numpy.ndarray): 1-D `float64` query vector.
            query_norm (float): L2 norm of `query_f64`.
            unit_query (numpy.ndarray): 1-D unit-normalized `float64` query.
            limit (int): Target top-`k` hit count.

        Returns:
            numpy.ndarray: Sorted 1-D `int32` candidate row positions.
        """
        scaled_query, error_margin = self._scale_query(unit_query)
        lower_bound, block_keep_mask, active_blocks = seed_and_build_mask(
            self.centroids,
            self.centroid_norms,
            self.cluster_block_offsets,
            self.packed,
            self.block_positions,
            self.block_lengths,
            self.block_bounds,
            rows,
            norms,
            query_f64,
            query_norm,
            unit_query,
            scaled_query,
            limit,
        )
        score_cutoff = np.nextafter(np.float32(lower_bound - error_margin), np.float32(-np.inf))
        hit_mask = packed_hit_blocks(
            self.packed, block_keep_mask, scaled_query, score_cutoff, active_blocks
        )
        return collect_hit_candidates(
            self.packed,
            self.block_positions,
            self.block_lengths,
            hit_mask,
            scaled_query,
            score_cutoff,
        )

    def candidates_approx_one(
        self,
        rows: np.ndarray,
        norms: np.ndarray,
        query_f64: np.ndarray,
        query_norm: float,
        unit_query: np.ndarray,
        limit: int,
        nprobe: int,
    ) -> np.ndarray:
        """Return candidate row positions from the `nprobe` nearest clusters.

        Falls back to `candidates_exact_one` when `nprobe >= self.cluster_count`.

        Args:
            rows (numpy.ndarray): 2-D base document vectors.
            norms (numpy.ndarray): 1-D `float64` base row norms.
            query_f64 (numpy.ndarray): 1-D `float64` query vector.
            query_norm (float): L2 norm of `query_f64`.
            unit_query (numpy.ndarray): 1-D unit-normalized `float64` query.
            limit (int): Target top-`k` hit count.
            nprobe (int): Positive number of nearest clusters to probe.

        Returns:
            numpy.ndarray: Sorted 1-D `int32` candidate row positions.
        """
        if nprobe >= self.cluster_count:
            return self.candidates_exact_one(rows, norms, query_f64, query_norm, unit_query, limit)
        scaled_query, error_margin = self._scale_query(unit_query)
        similarities = centroid_similarities(self.centroids, self.centroid_norms, unit_query)
        probed_clusters = np.argsort(-similarities)[:nprobe]
        selected_blocks = gather_cluster_blocks(self.cluster_block_offsets, probed_clusters)
        scores, block_maxima = score_selected_blocks(
            self.packed, self.block_lengths, selected_blocks, scaled_query
        )
        return select_approx_candidates(
            scores,
            block_maxima,
            self.block_positions,
            self.block_lengths,
            selected_blocks,
            rows,
            norms,
            query_f64,
            query_norm,
            error_margin,
            limit,
        )

    def _search_batch_approx(
        self,
        keys,
        rows,
        norms,
        queries_f64,
        query_norms,
        unit_queries,
        scaled_queries,
        error_margins,
        limit,
        nprobe,
    ):
        query_count = len(queries_f64)
        if parallel_enabled(query_count, 2):
            out_positions, out_scores, out_counts = approx_search_batch_parallel(
                self.centroids,
                self.centroid_norms,
                self.cluster_block_offsets,
                self.packed,
                self.block_positions,
                self.block_lengths,
                rows,
                norms,
                queries_f64,
                query_norms,
                unit_queries,
                scaled_queries,
                error_margins,
                limit,
                nprobe,
            )
        else:
            out_positions = np.full((query_count, limit), -1, dtype=np.int32)
            out_scores = np.full((query_count, limit), -np.inf, dtype=np.float64)
            out_counts = np.zeros(query_count, dtype=np.int32)
            for query_index in range(query_count):
                out_counts[query_index] = approx_search_one_serial(
                    self.centroids,
                    self.centroid_norms,
                    self.cluster_block_offsets,
                    self.packed,
                    self.block_positions,
                    self.block_lengths,
                    rows,
                    norms,
                    queries_f64[query_index],
                    query_norms[query_index],
                    unit_queries[query_index],
                    scaled_queries[query_index],
                    error_margins[query_index],
                    limit,
                    nprobe,
                    out_positions[query_index],
                    out_scores[query_index],
                )
        return [
            (
                keys[out_positions[index, : out_counts[index]]].tolist(),
                out_scores[index, : out_counts[index]].tolist(),
            )
            for index in range(query_count)
        ]

    def _search_batch_exact(
        self,
        keys,
        rows,
        norms,
        queries_f64,
        query_norms,
        unit_queries,
        scaled_queries,
        error_margins,
        limit,
        budget,
    ):
        query_count = len(queries_f64)
        block_count = len(self.packed)
        dimension_count = scaled_queries.shape[1]
        effective_budget = max(_MIN_BATCH_BUDGET, budget)
        memory_cap = effective_budget // max(1, block_count * 2)
        cache_cap = _QUERY_TILE_BYTES // max(1, dimension_count * 4)
        tile_size = min(query_count, max(8, (min(memory_cap, cache_cap) // 4) * 4))

        seed_fn = (
            seed_batch_masks_parallel
            if parallel_enabled(query_count, 2)
            else seed_batch_masks_serial
        )
        refine_fn = (
            refine_batch_hits_parallel
            if parallel_enabled(query_count, 2)
            else refine_batch_hits_serial
        )
        results = []
        for start in range(0, query_count, tile_size):
            stop = min(query_count, start + tile_size)
            keep_masks, score_cutoffs = seed_fn(
                self.centroids,
                self.centroid_norms,
                self.cluster_block_offsets,
                self.packed,
                self.block_positions,
                self.block_lengths,
                self.block_bounds,
                rows,
                norms,
                queries_f64[start:stop],
                query_norms[start:stop],
                unit_queries[start:stop],
                scaled_queries[start:stop],
                error_margins[start:stop],
                limit,
            )
            block_keep_mask = np.ascontiguousarray(keep_masks.T)
            block_hit_mask = packed_batch_hit_blocks(
                self.packed, block_keep_mask, scaled_queries[start:stop], score_cutoffs
            )
            hit_masks = np.ascontiguousarray(block_hit_mask.T)
            out_positions, out_scores, out_counts = refine_fn(
                self.packed,
                self.block_positions,
                self.block_lengths,
                hit_masks,
                rows,
                norms,
                queries_f64[start:stop],
                query_norms[start:stop],
                scaled_queries[start:stop],
                score_cutoffs,
                limit,
            )
            for local_index in range(stop - start):
                retained = int(out_counts[local_index])
                results.append(
                    (
                        keys[out_positions[local_index, :retained]].tolist(),
                        out_scores[local_index, :retained].tolist(),
                    )
                )
        return results

    def search_batch(
        self,
        keys: np.ndarray,
        rows: np.ndarray,
        norms: np.ndarray,
        prepared_queries: Sequence[tuple[np.ndarray, float, np.ndarray]],
        limit: int,
        budget: int,
        nprobe: int | None = None,
    ) -> list[tuple[list[int], list[float]]]:
        """Run exact or approximate `nprobe` IVF search across a batch of queries.

        Args:
            keys (numpy.ndarray): 1-D `int64` document rowids aligned with `rows`.
            rows (numpy.ndarray): 2-D base document vectors.
            norms (numpy.ndarray): 1-D `float64` base row norms.
            prepared_queries (Sequence[tuple[numpy.ndarray, float, numpy.ndarray]]):
                `(query_f64, query_norm, unit_query)` tuples.
            limit (int): Maximum number of hits per query.
            budget (int): Workspace memory budget in bytes for query tiling.
            nprobe (int | None): Optional positive cluster probe count; omit
                for exact search.

        Returns:
            list[tuple[list[int], list[float]]]: Per-query `(rowids, scores)`
                pairs ranked by descending cosine similarity.
        """
        queries_f64 = np.ascontiguousarray(np.stack([item[0] for item in prepared_queries]))
        query_norms = np.array([item[1] for item in prepared_queries], dtype=np.float64)
        unit_queries = np.ascontiguousarray(np.stack([item[2] for item in prepared_queries]))
        scaled_queries = np.ascontiguousarray(
            (unit_queries * self.scales_f64[None, :]).astype(np.float32)
        )
        error_margins = (
            0.5 * np.abs(scaled_queries).sum(axis=1, dtype=np.float64)
            + (scaled_queries.shape[1] + 8) * _F32_EPS
        )
        if nprobe is not None and nprobe < self.cluster_count:
            return self._search_batch_approx(
                keys,
                rows,
                norms,
                queries_f64,
                query_norms,
                unit_queries,
                scaled_queries,
                error_margins,
                limit,
                nprobe,
            )
        return self._search_batch_exact(
            keys,
            rows,
            norms,
            queries_f64,
            query_norms,
            unit_queries,
            scaled_queries,
            error_margins,
            limit,
            budget,
        )
