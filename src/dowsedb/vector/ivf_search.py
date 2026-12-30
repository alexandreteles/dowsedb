"""Numba IVF search kernels: centroid scoring, spherical-cap masking, and candidate selection."""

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
def centroid_similarities(centroids, centroid_norms, unit_query):
    """Compute exact float64 cosine similarities between *unit_query* and each centroid."""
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
    centroids,
    centroid_norms,
    cluster_block_offsets,
    packed_blocks,
    block_positions,
    block_lengths,
    block_bounds,
    rows,
    norms,
    query_f64,
    query_norm,
    unit_query,
    scaled_query,
    limit,
):
    """Establish an exact float64 lower bound from top clusters and build a conservative block mask."""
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
def gather_cluster_blocks(cluster_block_offsets, selected_clusters):
    """Collect block indices for *selected_clusters* in ascending memory order."""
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
):
    """Prune probed block scores using the half-margin bound and return sorted row positions."""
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
    centroids,
    centroid_norms,
    cluster_block_offsets,
    packed_blocks,
    block_positions,
    block_lengths,
    rows,
    norms,
    query_f64,
    query_norm,
    unit_query,
    scaled_query,
    error_margin,
    limit,
    nprobe,
    out_positions,
    out_scores,
):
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
    centroids,
    centroid_norms,
    cluster_block_offsets,
    packed_blocks,
    block_positions,
    block_lengths,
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
    centroids,
    centroid_norms,
    cluster_block_offsets,
    packed_blocks,
    block_positions,
    block_lengths,
    block_bounds,
    rows,
    norms,
    queries_f64,
    query_norms,
    unit_queries,
    scaled_queries,
    error_margins,
    limit,
):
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
    centroids,
    centroid_norms,
    cluster_block_offsets,
    packed_blocks,
    block_positions,
    block_lengths,
    block_bounds,
    rows,
    norms,
    queries_f64,
    query_norms,
    unit_queries,
    scaled_queries,
    error_margins,
    limit,
):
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
    packed_blocks,
    block_positions,
    block_lengths,
    hit_masks,
    rows,
    norms,
    queries_f64,
    query_norms,
    scaled_queries,
    score_cutoffs,
    limit,
):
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
    packed_blocks,
    block_positions,
    block_lengths,
    hit_masks,
    rows,
    norms,
    queries_f64,
    query_norms,
    scaled_queries,
    score_cutoffs,
    limit,
):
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
