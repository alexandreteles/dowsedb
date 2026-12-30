"""64-lane SIMD kernels for transposed int8-packed float blocks.

Each block has shape `(dim, 64)` so coordinate `dim` of 64 consecutive
documents sits contiguously in memory and vectorizes across SIMD lanes. Inner
block helpers use `inline="always"` so LLVM inlines them into cached outer
callers without losing vectorization across Numba cache boundaries.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .parallel import parallel_enabled

PACKED_ROWS: int = 64
"""Number of vector lanes packed into one transposed SIMD block."""

_PAR_PACKED_BLOCKS = 256
_PAR_SELECTED_BLOCKS = 128
_PAR_BATCH_BLOCKS = 64


@njit(inline="always", fastmath={"contract"})
def score_packed_block(
    packed_blocks: np.ndarray,
    block_index: int,
    scaled_query: np.ndarray,
    lane_scores: np.ndarray,
) -> None:
    """Compute approximate dot products for all 64 lanes of one packed block.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` array of shape
            `(B, dim, 64)`.
        block_index (int): Index of the block to score.
        scaled_query (numpy.ndarray): 1-D `float32` scale-weighted query vector.
        lane_scores (numpy.ndarray): Pre-allocated `float32` output buffer of
            length 64.
    """
    dimension_count = len(scaled_query)
    unrolled_end = dimension_count // 4 * 4
    for lane in range(PACKED_ROWS):
        lane_scores[lane] = np.float32(0.0)
    # Accumulate four coordinates per inner pass to reduce write-back pressure.
    for dim in range(0, unrolled_end, 4):
        weight_0 = scaled_query[dim]
        weight_1 = scaled_query[dim + 1]
        weight_2 = scaled_query[dim + 2]
        weight_3 = scaled_query[dim + 3]
        for lane in range(PACKED_ROWS):
            pair_01 = (
                packed_blocks[block_index, dim, lane] * weight_0
                + packed_blocks[block_index, dim + 1, lane] * weight_1
            )
            pair_23 = (
                packed_blocks[block_index, dim + 2, lane] * weight_2
                + packed_blocks[block_index, dim + 3, lane] * weight_3
            )
            lane_scores[lane] += pair_01 + pair_23
    for dim in range(unrolled_end, dimension_count):
        weight = scaled_query[dim]
        for lane in range(PACKED_ROWS):
            lane_scores[lane] += packed_blocks[block_index, dim, lane] * weight


@njit(inline="always", fastmath={"contract"})
def max_lane_score(lane_scores: np.ndarray) -> np.float32:
    """Return the maximum `float32` score across all 64 lanes.

    Args:
        lane_scores (numpy.ndarray): 1-D `float32` lane score buffer of length
            64.

    Returns:
        numpy.float32: Largest value in `lane_scores`.
    """
    best_score = lane_scores[0]
    for lane in range(1, PACKED_ROWS):
        if lane_scores[lane] > best_score:
            best_score = lane_scores[lane]
    return best_score


@njit(cache=True, fastmath={"contract"})
def _packed_scores_serial(packed_blocks, scaled_query):
    scores = np.empty((len(packed_blocks), PACKED_ROWS), dtype=np.float32)
    for block_index in range(len(packed_blocks)):
        score_packed_block(packed_blocks, block_index, scaled_query, scores[block_index])
    return scores.ravel()


@njit(cache=True, fastmath={"contract"}, parallel=True)
def _packed_scores_parallel(packed_blocks, scaled_query):
    scores = np.empty((len(packed_blocks), PACKED_ROWS), dtype=np.float32)
    for block_index in prange(len(packed_blocks)):
        score_packed_block(packed_blocks, block_index, scaled_query, scores[block_index])
    return scores.ravel()


def packed_scores(packed_blocks: np.ndarray, scaled_query: np.ndarray) -> np.ndarray:
    """Score every block in a flat packed matrix against `scaled_query`.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` array of shape `(B, dim, 64)`.
        scaled_query (numpy.ndarray): 1-D `float32` scale-weighted query vector.

    Returns:
        numpy.ndarray: Flattened 1-D `float32` score array of length `B * 64`.
    """
    if parallel_enabled(len(packed_blocks), _PAR_PACKED_BLOCKS):
        return _packed_scores_parallel(packed_blocks, scaled_query)
    return _packed_scores_serial(packed_blocks, scaled_query)


@njit(cache=True, fastmath={"contract"})
def _hit_blocks_serial(packed_blocks, block_keep_mask, scaled_query, score_cutoff):
    block_count = len(packed_blocks)
    hit_mask = np.zeros(block_count, dtype=np.uint8)
    lane_scores = np.empty(PACKED_ROWS, dtype=np.float32)
    for block_index in range(block_count):
        if block_keep_mask[block_index] == 0:
            continue
        score_packed_block(packed_blocks, block_index, scaled_query, lane_scores)
        if max_lane_score(lane_scores) >= score_cutoff:
            hit_mask[block_index] = np.uint8(1)
    return hit_mask


@njit(cache=True, fastmath={"contract"}, parallel=True)
def _hit_blocks_parallel(packed_blocks, block_keep_mask, scaled_query, score_cutoff):
    block_count = len(packed_blocks)
    hit_mask = np.zeros(block_count, dtype=np.uint8)
    for block_index in prange(block_count):
        if block_keep_mask[block_index] == 0:
            continue
        lane_scores = np.empty(PACKED_ROWS, dtype=np.float32)
        score_packed_block(packed_blocks, block_index, scaled_query, lane_scores)
        if max_lane_score(lane_scores) >= score_cutoff:
            hit_mask[block_index] = np.uint8(1)
    return hit_mask


def packed_hit_blocks(
    packed_blocks: np.ndarray,
    block_keep_mask: np.ndarray,
    scaled_query: np.ndarray,
    score_cutoff: np.float32,
    active_blocks: int,
) -> np.ndarray:
    """Mark active blocks whose maximum lane score meets `score_cutoff`.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` array of shape `(B, dim, 64)`.
        block_keep_mask (numpy.ndarray): 1-D `uint8` mask of candidate blocks.
        scaled_query (numpy.ndarray): 1-D `float32` scale-weighted query vector.
        score_cutoff (numpy.float32): Conservative lower-bound score cutoff.
        active_blocks (int): Count of non-zero entries in `block_keep_mask`,
            used to gate parallel execution.

    Returns:
        numpy.ndarray: 1-D `uint8` mask with `1` for blocks that pass
            `score_cutoff`.
    """
    if parallel_enabled(active_blocks, _PAR_PACKED_BLOCKS):
        return _hit_blocks_parallel(packed_blocks, block_keep_mask, scaled_query, score_cutoff)
    return _hit_blocks_serial(packed_blocks, block_keep_mask, scaled_query, score_cutoff)


@njit(inline="always", fastmath={"contract"})
def _finalize_selected_block(lane_scores, valid_lanes):
    best_score = np.float32(-np.inf)
    for lane in range(valid_lanes):
        if lane_scores[lane] > best_score:
            best_score = lane_scores[lane]
    for lane in range(valid_lanes, PACKED_ROWS):
        lane_scores[lane] = np.float32(-np.inf)
    return best_score


@njit(cache=True, fastmath={"contract"})
def score_selected_blocks_serial(
    packed_blocks: np.ndarray,
    block_lengths: np.ndarray,
    selected_blocks: np.ndarray,
    scaled_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score an ordered list of block indices serially and track valid maxima.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` array of shape `(B, dim, 64)`.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        selected_blocks (numpy.ndarray): 1-D integer block indices to score.
        scaled_query (numpy.ndarray): 1-D `float32` scale-weighted query vector.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: `(scores, block_maxima)` where
            `scores` has shape `(len(selected_blocks), 64)` (`-inf` on padded
            lanes) and `block_maxima` has shape `(len(selected_blocks),)`.
    """
    selected_count = len(selected_blocks)
    scores = np.empty((selected_count, PACKED_ROWS), dtype=np.float32)
    block_maxima = np.full(selected_count, np.float32(-np.inf), dtype=np.float32)
    for position in range(selected_count):
        block_index = selected_blocks[position]
        score_packed_block(packed_blocks, block_index, scaled_query, scores[position])
        block_maxima[position] = _finalize_selected_block(
            scores[position], int(block_lengths[block_index])
        )
    return scores, block_maxima


@njit(cache=True, fastmath={"contract"}, parallel=True)
def _score_selected_blocks_parallel(packed_blocks, block_lengths, selected_blocks, scaled_query):
    selected_count = len(selected_blocks)
    scores = np.empty((selected_count, PACKED_ROWS), dtype=np.float32)
    block_maxima = np.full(selected_count, np.float32(-np.inf), dtype=np.float32)
    for position in prange(selected_count):
        block_index = selected_blocks[position]
        score_packed_block(packed_blocks, block_index, scaled_query, scores[position])
        block_maxima[position] = _finalize_selected_block(
            scores[position], int(block_lengths[block_index])
        )
    return scores, block_maxima


def score_selected_blocks(
    packed_blocks: np.ndarray,
    block_lengths: np.ndarray,
    selected_blocks: np.ndarray,
    scaled_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score `selected_blocks` in parallel when large enough, otherwise serially.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` array of shape `(B, dim, 64)`.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        selected_blocks (numpy.ndarray): 1-D integer block indices to score.
        scaled_query (numpy.ndarray): 1-D `float32` scale-weighted query vector.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: `(scores, block_maxima)` arrays
            with dtype `float32`.
    """
    if parallel_enabled(len(selected_blocks), _PAR_SELECTED_BLOCKS):
        return _score_selected_blocks_parallel(
            packed_blocks, block_lengths, selected_blocks, scaled_query
        )
    return score_selected_blocks_serial(packed_blocks, block_lengths, selected_blocks, scaled_query)


@njit(cache=True, fastmath={"contract"})
def collect_hit_candidates(
    packed_blocks: np.ndarray,
    block_positions: np.ndarray,
    block_lengths: np.ndarray,
    hit_mask: np.ndarray,
    scaled_query: np.ndarray,
    score_cutoff: np.float32,
) -> np.ndarray:
    """Re-score marked hit blocks and return sorted candidate row positions.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` array of shape `(B, dim, 64)`.
        block_positions (numpy.ndarray): 2-D `int32` original row positions of
            shape `(B, 64)`.
        block_lengths (numpy.ndarray): 1-D `uint8` valid lane counts per block.
        hit_mask (numpy.ndarray): 1-D `uint8` mask of candidate hit blocks.
        scaled_query (numpy.ndarray): 1-D `float32` scale-weighted query vector.
        score_cutoff (numpy.float32): Conservative lower-bound score cutoff.

    Returns:
        numpy.ndarray: Sorted 1-D `int32` candidate row positions.
    """
    lane_scores = np.empty(PACKED_ROWS, dtype=np.float32)
    candidates = np.empty(128, dtype=np.int32)
    candidate_count = 0
    for block_index in range(len(hit_mask)):
        if hit_mask[block_index] == 0:
            continue
        score_packed_block(packed_blocks, block_index, scaled_query, lane_scores)
        valid_lanes = int(block_lengths[block_index])
        for lane in range(valid_lanes):
            if lane_scores[lane] >= score_cutoff:
                if candidate_count == len(candidates):
                    resized = np.empty(len(candidates) * 2, dtype=np.int32)
                    resized[:candidate_count] = candidates
                    candidates = resized
                candidates[candidate_count] = block_positions[block_index, lane]
                candidate_count += 1
    result = candidates[:candidate_count]
    result.sort()
    return result


@njit(inline="always", fastmath={"contract"})
def _score_query_quad(
    packed_blocks,
    block_index,
    scaled_queries,
    base_query,
    keep_0,
    keep_1,
    keep_2,
    keep_3,
    scores_0,
    scores_1,
    scores_2,
    scores_3,
    score_cutoffs,
    block_hit_mask,
):
    """Score four queries together against one L1-resident block, converting int8 codes once."""
    for lane in range(PACKED_ROWS):
        scores_0[lane] = np.float32(0.0)
        scores_1[lane] = np.float32(0.0)
        scores_2[lane] = np.float32(0.0)
        scores_3[lane] = np.float32(0.0)
    for dim in range(scaled_queries.shape[1]):
        weight_0 = scaled_queries[base_query, dim]
        weight_1 = scaled_queries[base_query + 1, dim]
        weight_2 = scaled_queries[base_query + 2, dim]
        weight_3 = scaled_queries[base_query + 3, dim]
        for lane in range(PACKED_ROWS):
            code = np.float32(packed_blocks[block_index, dim, lane])
            scores_0[lane] += code * weight_0
            scores_1[lane] += code * weight_1
            scores_2[lane] += code * weight_2
            scores_3[lane] += code * weight_3
    if keep_0 and max_lane_score(scores_0) >= score_cutoffs[base_query]:
        block_hit_mask[block_index, base_query] = np.uint8(1)
    if keep_1 and max_lane_score(scores_1) >= score_cutoffs[base_query + 1]:
        block_hit_mask[block_index, base_query + 1] = np.uint8(1)
    if keep_2 and max_lane_score(scores_2) >= score_cutoffs[base_query + 2]:
        block_hit_mask[block_index, base_query + 2] = np.uint8(1)
    if keep_3 and max_lane_score(scores_3) >= score_cutoffs[base_query + 3]:
        block_hit_mask[block_index, base_query + 3] = np.uint8(1)


@njit(inline="always", fastmath={"contract"})
def _score_single_batch_query(
    packed_blocks,
    block_index,
    scaled_queries,
    query_index,
    lane_scores,
    score_cutoffs,
    block_hit_mask,
):
    score_packed_block(packed_blocks, block_index, scaled_queries[query_index], lane_scores)
    if max_lane_score(lane_scores) >= score_cutoffs[query_index]:
        block_hit_mask[block_index, query_index] = np.uint8(1)


@njit(inline="always", fastmath={"contract"})
def _scan_block_for_batch(
    packed_blocks,
    block_index,
    block_keep_mask,
    scaled_queries,
    score_cutoffs,
    block_hit_mask,
    scores_0,
    scores_1,
    scores_2,
    scores_3,
):
    query_count = len(scaled_queries)
    quad_end = query_count // 4 * 4
    for base_query in range(0, quad_end, 4):
        keep_0 = block_keep_mask[block_index, base_query]
        keep_1 = block_keep_mask[block_index, base_query + 1]
        keep_2 = block_keep_mask[block_index, base_query + 2]
        keep_3 = block_keep_mask[block_index, base_query + 3]
        active_queries = int(keep_0) + int(keep_1) + int(keep_2) + int(keep_3)
        if active_queries == 0:
            continue
        if active_queries >= 2:
            _score_query_quad(
                packed_blocks,
                block_index,
                scaled_queries,
                base_query,
                keep_0,
                keep_1,
                keep_2,
                keep_3,
                scores_0,
                scores_1,
                scores_2,
                scores_3,
                score_cutoffs,
                block_hit_mask,
            )
        else:
            offset = 0 if keep_0 else (1 if keep_1 else (2 if keep_2 else 3))
            _score_single_batch_query(
                packed_blocks,
                block_index,
                scaled_queries,
                base_query + offset,
                scores_0,
                score_cutoffs,
                block_hit_mask,
            )
    for query_index in range(quad_end, query_count):
        if block_keep_mask[block_index, query_index] != 0:
            _score_single_batch_query(
                packed_blocks,
                block_index,
                scaled_queries,
                query_index,
                scores_0,
                score_cutoffs,
                block_hit_mask,
            )


@njit(cache=True, fastmath={"contract"})
def _batch_hit_blocks_serial(packed_blocks, block_keep_mask, scaled_queries, score_cutoffs):
    block_count = len(packed_blocks)
    block_hit_mask = np.zeros((block_count, len(scaled_queries)), dtype=np.uint8)
    scores_0 = np.empty(PACKED_ROWS, dtype=np.float32)
    scores_1 = np.empty(PACKED_ROWS, dtype=np.float32)
    scores_2 = np.empty(PACKED_ROWS, dtype=np.float32)
    scores_3 = np.empty(PACKED_ROWS, dtype=np.float32)
    for block_index in range(block_count):
        _scan_block_for_batch(
            packed_blocks,
            block_index,
            block_keep_mask,
            scaled_queries,
            score_cutoffs,
            block_hit_mask,
            scores_0,
            scores_1,
            scores_2,
            scores_3,
        )
    return block_hit_mask


@njit(cache=True, fastmath={"contract"}, parallel=True)
def _batch_hit_blocks_parallel(packed_blocks, block_keep_mask, scaled_queries, score_cutoffs):
    block_count = len(packed_blocks)
    block_hit_mask = np.zeros((block_count, len(scaled_queries)), dtype=np.uint8)
    for block_index in prange(block_count):
        scores_0 = np.empty(PACKED_ROWS, dtype=np.float32)
        scores_1 = np.empty(PACKED_ROWS, dtype=np.float32)
        scores_2 = np.empty(PACKED_ROWS, dtype=np.float32)
        scores_3 = np.empty(PACKED_ROWS, dtype=np.float32)
        _scan_block_for_batch(
            packed_blocks,
            block_index,
            block_keep_mask,
            scaled_queries,
            score_cutoffs,
            block_hit_mask,
            scores_0,
            scores_1,
            scores_2,
            scores_3,
        )
    return block_hit_mask


def packed_batch_hit_blocks(
    packed_blocks: np.ndarray,
    block_keep_mask: np.ndarray,
    scaled_queries: np.ndarray,
    score_cutoffs: np.ndarray,
) -> np.ndarray:
    """Stream each packed block once across a tile of queries and mark hit blocks.

    Args:
        packed_blocks (numpy.ndarray): 3-D `int8` array of shape `(B, dim, 64)`.
        block_keep_mask (numpy.ndarray): 2-D `uint8` mask of shape `(B, Q)`.
        scaled_queries (numpy.ndarray): 2-D `float32` scale-weighted queries of
            shape `(Q, dim)`.
        score_cutoffs (numpy.ndarray): 1-D `float32` score cutoffs of length `Q`.

    Returns:
        numpy.ndarray: 2-D `uint8` hit mask of shape `(B, Q)`.
    """
    if parallel_enabled(len(packed_blocks), _PAR_BATCH_BLOCKS):
        return _batch_hit_blocks_parallel(
            packed_blocks, block_keep_mask, scaled_queries, score_cutoffs
        )
    return _batch_hit_blocks_serial(packed_blocks, block_keep_mask, scaled_queries, score_cutoffs)
