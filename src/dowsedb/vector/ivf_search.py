"""Numba IVF search kernels for centroid scoring, spherical-cap masking, and refinement.

Provides exact spherical-cap pruning masks and approximate `nprobe` search
kernels used by `dowsedb.vector.ivf.IVFIndex` for single and batched queries.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .kernels import cosine_similarities, exact_topk_into, push_top_float32
from .packed import (
    PACKED_ROWS,
    collect_hit_candidates,
    score_packed_block,
    score_selected_blocks_serial,
)


@njit(cache=True)
def centroid_similarities(
    centroids: np.ndarray, centroid_norms: np.ndarray, unit_query: np.ndarray
) -> np.ndarray:
    """Compute exact `float64` cosine similarities between `unit_query` and centroids.

    Args:
        centroids (numpy.ndarray): 2-D `float32` centroid matrix of shape
            `(C, dim)`.
        centroid_norms (numpy.ndarray): 1-D `float64` centroid L2 norms.
        unit_query (numpy.ndarray): 1-D unit-normalized `float64` query vector.

    Returns:
        numpy.ndarray: 1-D `float64` cosine similarities clamped to `[-1, 1]`.
    """
    cluster_count = len(centroids)
    dimension_count = len(unit_query)
    similarities = np.empty(cluster_count, dtype=np.float64)
    for cluster_index in range(cluster_count):
        dot = 0.0
        for dim in range(dimension_count):
            dot += np.float64(centroids[cluster_index, dim]) * unit_query[dim]
        cosine = dot / centroid_norms[cluster_index]
        similarities[cluster_index] = -1.0 if cosine < -1.0 else (1.0 if cosine > 1.0 else cosine)
    return similarities


@njit(cache=True)
def _seed_top_clusters(
    cluster_block_offsets,
    packed_blocks,
    block_positions,
    block_lengths,
    cluster_order,
    scaled_query,
    limit,
):
    """Score the closest clusters to obtain at least *limit* strong initial candidates."""
    cluster_count = len(cluster_order)
    min_seed_clusters = min(4, cluster_count)
    best_scores = np.empty(limit, dtype=np.float32)
    best_positions = np.empty(limit, dtype=np.int32)
    lane_scores = np.empty(PACKED_ROWS, dtype=np.float32)
    filled = 0
    seen_documents = 0
    seed_end = 0
    for rank in range(cluster_count):
        if rank >= min_seed_clusters and seen_documents >= limit:
            break
        seed_end = rank + 1
        cluster_index = cluster_order[rank]
        for block_index in range(
            cluster_block_offsets[cluster_index], cluster_block_offsets[cluster_index + 1]
        ):
            score_packed_block(packed_blocks, block_index, scaled_query, lane_scores)
            valid_lanes = int(block_lengths[block_index])
            seen_documents += valid_lanes
            for lane in range(valid_lanes):
                filled = push_top_float32(
                    best_scores,
                    best_positions,
                    filled,
                    limit,
                    lane_scores[lane],
                    block_positions[block_index, lane],
                )
    return best_positions[:filled], seed_end


@njit(cache=True)
def _build_spherical_cap_mask(
    cluster_block_offsets,
    block_bounds,
    cluster_similarities,
    cluster_order,
    seed_end,
    total_blocks,
    lower_bound,
):
    """Mark every block whose spherical-cap upper bound can still reach *lower_bound*."""
    block_keep_mask = np.zeros(total_blocks, dtype=np.uint8)
    active_blocks = 0
    for rank in range(seed_end):
        cluster_index = cluster_order[rank]
        for block_index in range(
            cluster_block_offsets[cluster_index], cluster_block_offsets[cluster_index + 1]
        ):
            block_keep_mask[block_index] = np.uint8(1)
            active_blocks += 1
    safe_threshold = lower_bound - 1e-5
    for rank in range(seed_end, len(cluster_order)):
        cluster_index = cluster_order[rank]
        cos_query = cluster_similarities[cluster_index]
        sin_query = math.sqrt(max(0.0, 1.0 - cos_query * cos_query))
        for block_index in range(
            cluster_block_offsets[cluster_index], cluster_block_offsets[cluster_index + 1]
        ):
            cos_cap = float(block_bounds[block_index, 0])
            sin_cap = float(block_bounds[block_index, 1])
            if cos_query >= cos_cap or cos_query * cos_cap + sin_query * sin_cap >= safe_threshold:
                block_keep_mask[block_index] = np.uint8(1)
                active_blocks += 1
    return block_keep_mask, active_blocks


@njit(cache=True)
def seed_and_build_mask(
    centroids: np.ndarray,
    centroid_norms: np.ndarray,
    cluster_block_offsets: np.ndarray,
    packed_blocks: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    block_bounds: np.ndarray,
    rows: np.ndarray,
    norms: np.ndarray,
    query_f64: np.ndarray,
    query_norm: float,
    unit_query: np.ndarray,
    scaled_query: np.ndarray,
    limit: int,
) -> tuple[float, np.ndarray, int]:
    """Compute an exact `float64` lower bound and build a conservative block mask.

    Scores the nearest seed clusters first, computes the minimum exact cosine
    among the top `limit` seed hits, and marks every block whose spherical-cap
    upper bound can still reach that lower bound.

    Args:
        centroids (numpy.ndarray): 2-D `float32` cluster centroids `(C, dim)`.
        centroid_norms (numpy.ndarray): 1-D `float64` centroid norms.
        cluster_block_offsets (numpy.ndarray): 1-D `int64` CSR block offsets.
        packed_blocks (numpy.ndarray): 3-D `int8` packed SIMD blocks.
        block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        block_bounds (numpy.ndarray): 2-D `float32` `(cos, sin)` cap bounds.
        rows (numpy.ndarray): 2-D base document vectors.
        norms (numpy.ndarray): 1-D `float64` base row norms.
        query_f64 (numpy.ndarray): 1-D `float64` query vector.
        query_norm (float): L2 norm of `query_f64`.
        unit_query (numpy.ndarray): 1-D unit-normalized `float64` query vector.
        scaled_query (numpy.ndarray): 1-D `float32` scale-weighted query vector.
        limit (int): Target top-`k` hit count.

    Returns:
        tuple[float, numpy.ndarray, int]: `(lower_bound, block_keep_mask,
            active_blocks)`.
    """
    similarities = centroid_similarities(centroids, centroid_norms, unit_query)
    cluster_order = np.argsort(-similarities)
    seed_positions, seed_end = _seed_top_clusters(
        cluster_block_offsets,
        packed_blocks,
        block_positions,
        block_lengths,
        cluster_order,
        scaled_query,
        limit,
    )
    exact_seed_scores = cosine_similarities(rows, norms, query_f64, query_norm, seed_positions)
    lower_bound = float(exact_seed_scores.min())
    block_keep_mask, active_blocks = _build_spherical_cap_mask(
        cluster_block_offsets,
        block_bounds,
        similarities,
        cluster_order,
        seed_end,
        len(packed_blocks),
        lower_bound,
    )
    return lower_bound, block_keep_mask, active_blocks


@njit(cache=True)
def gather_cluster_blocks(
    cluster_block_offsets: np.ndarray, selected_clusters: np.ndarray
) -> np.ndarray:
    """Collect block indices for `selected_clusters` in ascending memory order.

    Args:
        cluster_block_offsets (numpy.ndarray): 1-D `int64` CSR block offsets.
        selected_clusters (numpy.ndarray): 1-D integer cluster IDs to probe.

    Returns:
        numpy.ndarray: Sorted 1-D `int64` array of block indices.
    """
    total_blocks = 0
    for index in range(len(selected_clusters)):
        cluster_index = selected_clusters[index]
        total_blocks += (
            cluster_block_offsets[cluster_index + 1] - cluster_block_offsets[cluster_index]
        )
    selected_blocks = np.empty(total_blocks, dtype=np.int64)
    write_pos = 0
    for index in range(len(selected_clusters)):
        cluster_index = selected_clusters[index]
        for block_index in range(
            cluster_block_offsets[cluster_index], cluster_block_offsets[cluster_index + 1]
        ):
            selected_blocks[write_pos] = block_index
            write_pos += 1
    selected_blocks.sort()
    return selected_blocks


@njit(cache=True)
def _all_selected_positions(block_positions, block_lengths, selected_blocks, total_documents):
    candidates = np.empty(total_documents, dtype=np.int32)
    write_pos = 0
    for position in range(len(selected_blocks)):
        block_index = selected_blocks[position]
        for lane in range(int(block_lengths[block_index])):
            candidates[write_pos] = block_positions[block_index, lane]
            write_pos += 1
    candidates.sort()
    return candidates


@njit(cache=True)
def _top_estimated_positions(
    scores, block_maxima, block_positions, block_lengths, selected_blocks, limit
):
    best_scores = np.empty(limit, dtype=np.float32)
    best_positions = np.empty(limit, dtype=np.int32)
    filled = 0
    for position in range(len(selected_blocks)):
        if filled == limit and block_maxima[position] <= best_scores[0]:
            continue
        block_index = selected_blocks[position]
        for lane in range(int(block_lengths[block_index])):
            filled = push_top_float32(
                best_scores,
                best_positions,
                filled,
                limit,
                scores[position, lane],
                block_positions[block_index, lane],
            )
    return best_positions[:filled]


@njit(cache=True)
def _filter_selected_candidates(
    scores, block_maxima, block_positions, block_lengths, selected_blocks, score_cutoff
):
    candidates = np.empty(128, dtype=np.int32)
    candidate_count = 0
    for position in range(len(selected_blocks)):
        if block_maxima[position] < score_cutoff:
            continue
        block_index = selected_blocks[position]
        for lane in range(int(block_lengths[block_index])):
            if scores[position, lane] >= score_cutoff:
                if candidate_count == len(candidates):
                    resized = np.empty(len(candidates) * 2, dtype=np.int32)
                    resized[:candidate_count] = candidates
                    candidates = resized
                candidates[candidate_count] = block_positions[block_index, lane]
                candidate_count += 1
    result = candidates[:candidate_count]
    result.sort()
    return result


@njit(cache=True)
def select_approx_candidates(
    scores: np.ndarray,
    block_maxima: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    selected_blocks: np.ndarray,
    rows: np.ndarray,
    norms: np.ndarray,
    query_f64: np.ndarray,
    query_norm: float,
    error_margin: float,
    limit: int,
) -> np.ndarray:
    """Prune probed block scores using `error_margin` and return sorted row positions.

    Args:
        scores (numpy.ndarray): 2-D `float32` lane scores for `selected_blocks`.
        block_maxima (numpy.ndarray): 1-D `float32` max lane score per selected
            block.
        block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        selected_blocks (numpy.ndarray): 1-D `int64` probed block indices.
        rows (numpy.ndarray): 2-D base document vectors.
        norms (numpy.ndarray): 1-D `float64` base row norms.
        query_f64 (numpy.ndarray): 1-D `float64` query vector.
        query_norm (float): L2 norm of `query_f64`.
        error_margin (float): Quantization error margin for the query.
        limit (int): Target top-`k` hit count.

    Returns:
        numpy.ndarray: Sorted 1-D `int32` candidate row positions.
    """
    total_documents = 0
    for position in range(len(selected_blocks)):
        total_documents += int(block_lengths[selected_blocks[position]])
    if total_documents <= limit:
        return _all_selected_positions(
            block_positions, block_lengths, selected_blocks, total_documents
        )
    top_positions = _top_estimated_positions(
        scores, block_maxima, block_positions, block_lengths, selected_blocks, limit
    )
    lower_bound = float(
        cosine_similarities(rows, norms, query_f64, query_norm, top_positions).min()
    )
    score_cutoff = np.nextafter(np.float32(lower_bound - error_margin), np.float32(-np.inf))
    return _filter_selected_candidates(
        scores, block_maxima, block_positions, block_lengths, selected_blocks, score_cutoff
    )


@njit(cache=True)
def approx_search_one_serial(
    centroids: np.ndarray,
    centroid_norms: np.ndarray,
    cluster_block_offsets: np.ndarray,
    packed_blocks: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    rows: np.ndarray,
    norms: np.ndarray,
    query_f64: np.ndarray,
    query_norm: float,
    unit_query: np.ndarray,
    scaled_query: np.ndarray,
    error_margin: float,
    limit: int,
    nprobe: int,
    out_positions: np.ndarray,
    out_scores: np.ndarray,
) -> int:
    """Run approximate `nprobe` IVF search for one query into pre-allocated buffers.

    Args:
        centroids (numpy.ndarray): 2-D `float32` cluster centroids.
        centroid_norms (numpy.ndarray): 1-D `float64` centroid norms.
        cluster_block_offsets (numpy.ndarray): 1-D `int64` CSR block offsets.
        packed_blocks (numpy.ndarray): 3-D `int8` packed SIMD blocks.
        block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        rows (numpy.ndarray): 2-D base document vectors.
        norms (numpy.ndarray): 1-D `float64` base row norms.
        query_f64 (numpy.ndarray): 1-D `float64` query vector.
        query_norm (float): L2 norm of `query_f64`.
        unit_query (numpy.ndarray): 1-D unit-normalized `float64` query vector.
        scaled_query (numpy.ndarray): 1-D `float32` scale-weighted query vector.
        error_margin (float): Quantization error margin for the query.
        limit (int): Maximum number of hits to keep.
        nprobe (int): Number of nearest clusters to probe.
        out_positions (numpy.ndarray): Pre-allocated `int32` output buffer.
        out_scores (numpy.ndarray): Pre-allocated `float64` output buffer.

    Returns:
        int: Number of valid hits written to `out_positions` and `out_scores`.
    """
    similarities = centroid_similarities(centroids, centroid_norms, unit_query)
    probed_clusters = np.argsort(-similarities)[: min(nprobe, len(centroids))]
    selected_blocks = gather_cluster_blocks(cluster_block_offsets, probed_clusters)
    scores, block_maxima = score_selected_blocks_serial(
        packed_blocks, block_lengths, selected_blocks, scaled_query
    )
    candidates = select_approx_candidates(
        scores,
        block_maxima,
        block_positions,
        block_lengths,
        selected_blocks,
        rows,
        norms,
        query_f64,
        query_norm,
        error_margin,
        limit,
    )
    return exact_topk_into(
        rows, norms, query_f64, query_norm, candidates, limit, out_positions, out_scores
    )


@njit(cache=True, parallel=True)
def approx_search_batch_parallel(
    centroids: np.ndarray,
    centroid_norms: np.ndarray,
    cluster_block_offsets: np.ndarray,
    packed_blocks: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    rows: np.ndarray,
    norms: np.ndarray,
    queries_f64: np.ndarray,
    query_norms: np.ndarray,
    unit_queries: np.ndarray,
    scaled_queries: np.ndarray,
    error_margins: np.ndarray,
    limit: int,
    nprobe: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run approximate `nprobe` IVF search across a query batch in parallel.

    Args:
        centroids (numpy.ndarray): 2-D `float32` cluster centroids.
        centroid_norms (numpy.ndarray): 1-D `float64` centroid norms.
        cluster_block_offsets (numpy.ndarray): 1-D `int64` CSR block offsets.
        packed_blocks (numpy.ndarray): 3-D `int8` packed SIMD blocks.
        block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        rows (numpy.ndarray): 2-D base document vectors.
        norms (numpy.ndarray): 1-D `float64` base row norms.
        queries_f64 (numpy.ndarray): 2-D `float64` query matrix `(Q, dim)`.
        query_norms (numpy.ndarray): 1-D `float64` query norms `(Q,)`.
        unit_queries (numpy.ndarray): 2-D unit-normalized `float64` queries.
        scaled_queries (numpy.ndarray): 2-D `float32` scale-weighted queries.
        error_margins (numpy.ndarray): 1-D `float64` per-query error margins.
        limit (int): Maximum number of hits per query.
        nprobe (int): Number of nearest clusters to probe per query.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
            `(out_positions, out_scores, out_counts)` arrays with shapes
            `(Q, limit)`, `(Q, limit)`, and `(Q,)`.
    """
    query_count = len(queries_f64)
    out_positions = np.full((query_count, limit), -1, dtype=np.int32)
    out_scores = np.full((query_count, limit), -np.inf, dtype=np.float64)
    out_counts = np.zeros(query_count, dtype=np.int32)
    for query_index in prange(query_count):
        out_counts[query_index] = approx_search_one_serial(
            centroids,
            centroid_norms,
            cluster_block_offsets,
            packed_blocks,
            block_positions,
            block_lengths,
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
    return out_positions, out_scores, out_counts


@njit(cache=True)
def seed_batch_masks_serial(
    centroids: np.ndarray,
    centroid_norms: np.ndarray,
    cluster_block_offsets: np.ndarray,
    packed_blocks: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    block_bounds: np.ndarray,
    rows: np.ndarray,
    norms: np.ndarray,
    queries_f64: np.ndarray,
    query_norms: np.ndarray,
    unit_queries: np.ndarray,
    scaled_queries: np.ndarray,
    error_margins: np.ndarray,
    limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spherical-cap block keep masks and score cutoffs serially.

    Args:
        centroids (numpy.ndarray): 2-D `float32` cluster centroids.
        centroid_norms (numpy.ndarray): 1-D `float64` centroid norms.
        cluster_block_offsets (numpy.ndarray): 1-D `int64` CSR block offsets.
        packed_blocks (numpy.ndarray): 3-D `int8` packed SIMD blocks.
        block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        block_bounds (numpy.ndarray): 2-D `float32` `(cos, sin)` cap bounds.
        rows (numpy.ndarray): 2-D base document vectors.
        norms (numpy.ndarray): 1-D `float64` base row norms.
        queries_f64 (numpy.ndarray): 2-D `float64` query tile `(Q, dim)`.
        query_norms (numpy.ndarray): 1-D `float64` query norms `(Q,)`.
        unit_queries (numpy.ndarray): 2-D unit-normalized `float64` queries.
        scaled_queries (numpy.ndarray): 2-D `float32` scale-weighted queries.
        error_margins (numpy.ndarray): 1-D `float64` per-query error margins.
        limit (int): Target top-`k` hit count.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: `(keep_masks, score_cutoffs)` with
            shapes `(Q, B)` (`uint8`) and `(Q,)` (`float32`).
    """
    query_count = len(queries_f64)
    keep_masks = np.zeros((query_count, len(packed_blocks)), dtype=np.uint8)
    score_cutoffs = np.empty(query_count, dtype=np.float32)
    for query_index in range(query_count):
        lower_bound, mask_row, _ = seed_and_build_mask(
            centroids,
            centroid_norms,
            cluster_block_offsets,
            packed_blocks,
            block_positions,
            block_lengths,
            block_bounds,
            rows,
            norms,
            queries_f64[query_index],
            query_norms[query_index],
            unit_queries[query_index],
            scaled_queries[query_index],
            limit,
        )
        keep_masks[query_index] = mask_row
        score_cutoffs[query_index] = np.nextafter(
            np.float32(lower_bound - error_margins[query_index]), np.float32(-np.inf)
        )
    return keep_masks, score_cutoffs


@njit(cache=True, parallel=True)
def seed_batch_masks_parallel(
    centroids: np.ndarray,
    centroid_norms: np.ndarray,
    cluster_block_offsets: np.ndarray,
    packed_blocks: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    block_bounds: np.ndarray,
    rows: np.ndarray,
    norms: np.ndarray,
    queries_f64: np.ndarray,
    query_norms: np.ndarray,
    unit_queries: np.ndarray,
    scaled_queries: np.ndarray,
    error_margins: np.ndarray,
    limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spherical-cap block keep masks and score cutoffs in parallel.

    Args:
        centroids (numpy.ndarray): 2-D `float32` cluster centroids.
        centroid_norms (numpy.ndarray): 1-D `float64` centroid norms.
        cluster_block_offsets (numpy.ndarray): 1-D `int64` CSR block offsets.
        packed_blocks (numpy.ndarray): 3-D `int8` packed SIMD blocks.
        block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        block_bounds (numpy.ndarray): 2-D `float32` `(cos, sin)` cap bounds.
        rows (numpy.ndarray): 2-D base document vectors.
        norms (numpy.ndarray): 1-D `float64` base row norms.
        queries_f64 (numpy.ndarray): 2-D `float64` query tile `(Q, dim)`.
        query_norms (numpy.ndarray): 1-D `float64` query norms `(Q,)`.
        unit_queries (numpy.ndarray): 2-D unit-normalized `float64` queries.
        scaled_queries (numpy.ndarray): 2-D `float32` scale-weighted queries.
        error_margins (numpy.ndarray): 1-D `float64` per-query error margins.
        limit (int): Target top-`k` hit count.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: `(keep_masks, score_cutoffs)` with
            shapes `(Q, B)` (`uint8`) and `(Q,)` (`float32`).
    """
    query_count = len(queries_f64)
    keep_masks = np.zeros((query_count, len(packed_blocks)), dtype=np.uint8)
    score_cutoffs = np.empty(query_count, dtype=np.float32)
    for query_index in prange(query_count):
        lower_bound, mask_row, _ = seed_and_build_mask(
            centroids,
            centroid_norms,
            cluster_block_offsets,
            packed_blocks,
            block_positions,
            block_lengths,
            block_bounds,
            rows,
            norms,
            queries_f64[query_index],
            query_norms[query_index],
            unit_queries[query_index],
            scaled_queries[query_index],
            limit,
        )
        keep_masks[query_index] = mask_row
        score_cutoffs[query_index] = np.nextafter(
            np.float32(lower_bound - error_margins[query_index]), np.float32(-np.inf)
        )
    return keep_masks, score_cutoffs


@njit(cache=True)
def refine_batch_hits_serial(
    packed_blocks: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    hit_masks: np.ndarray,
    rows: np.ndarray,
    norms: np.ndarray,
    queries_f64: np.ndarray,
    query_norms: np.ndarray,
    scaled_queries: np.ndarray,
    score_cutoffs: np.ndarray,
    limit: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refine candidate hit blocks in exact `float64` cosine serially.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` packed SIMD blocks.
        block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        hit_masks (numpy.ndarray): 2-D `uint8` hit block masks `(Q, B)`.
        rows (numpy.ndarray): 2-D base document vectors.
        norms (numpy.ndarray): 1-D `float64` base row norms.
        queries_f64 (numpy.ndarray): 2-D `float64` query tile `(Q, dim)`.
        query_norms (numpy.ndarray): 1-D `float64` query norms `(Q,)`.
        scaled_queries (numpy.ndarray): 2-D `float32` scale-weighted queries.
        score_cutoffs (numpy.ndarray): 1-D `float32` per-query score cutoffs.
        limit (int): Maximum number of hits per query.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
            `(out_positions, out_scores, out_counts)` arrays.
    """
    query_count = len(queries_f64)
    out_positions = np.full((query_count, limit), -1, dtype=np.int32)
    out_scores = np.full((query_count, limit), -np.inf, dtype=np.float64)
    out_counts = np.zeros(query_count, dtype=np.int32)
    for query_index in range(query_count):
        candidates = collect_hit_candidates(
            packed_blocks,
            block_positions,
            block_lengths,
            hit_masks[query_index],
            scaled_queries[query_index],
            score_cutoffs[query_index],
        )
        out_counts[query_index] = exact_topk_into(
            rows,
            norms,
            queries_f64[query_index],
            query_norms[query_index],
            candidates,
            limit,
            out_positions[query_index],
            out_scores[query_index],
        )
    return out_positions, out_scores, out_counts


@njit(cache=True, parallel=True)
def refine_batch_hits_parallel(
    packed_blocks: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    hit_masks: np.ndarray,
    rows: np.ndarray,
    norms: np.ndarray,
    queries_f64: np.ndarray,
    query_norms: np.ndarray,
    scaled_queries: np.ndarray,
    score_cutoffs: np.ndarray,
    limit: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refine candidate hit blocks in exact `float64` cosine in parallel.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` packed SIMD blocks.
        block_positions (numpy.ndarray): 2-D `int32` block-to-row indices.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        hit_masks (numpy.ndarray): 2-D `uint8` hit block masks `(Q, B)`.
        rows (numpy.ndarray): 2-D base document vectors.
        norms (numpy.ndarray): 1-D `float64` base row norms.
        queries_f64 (numpy.ndarray): 2-D `float64` query tile `(Q, dim)`.
        query_norms (numpy.ndarray): 1-D `float64` query norms `(Q,)`.
        scaled_queries (numpy.ndarray): 2-D `float32` scale-weighted queries.
        score_cutoffs (numpy.ndarray): 1-D `float32` per-query score cutoffs.
        limit (int): Maximum number of hits per query.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
            `(out_positions, out_scores, out_counts)` arrays.
    """
    query_count = len(queries_f64)
    out_positions = np.full((query_count, limit), -1, dtype=np.int32)
    out_scores = np.full((query_count, limit), -np.inf, dtype=np.float64)
    out_counts = np.zeros(query_count, dtype=np.int32)
    for query_index in prange(query_count):
        candidates = collect_hit_candidates(
            packed_blocks,
            block_positions,
            block_lengths,
            hit_masks[query_index],
            scaled_queries[query_index],
            score_cutoffs[query_index],
        )
        out_counts[query_index] = exact_topk_into(
            rows,
            norms,
            queries_f64[query_index],
            query_norms[query_index],
            candidates,
            limit,
            out_positions[query_index],
            out_scores[query_index],
        )
    return out_positions, out_scores, out_counts
