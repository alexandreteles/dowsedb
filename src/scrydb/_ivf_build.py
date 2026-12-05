"""Spherical k-means clustering and SIMD block packing for IVF float snapshots."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ._packed import PACKED_ROWS
from ._parallel import parallel_enabled

IVF_MIN_DOCS = 4096
_PAR_PACK_OPS = 2_000_000


def cluster_count_for_corpus(document_count: int) -> int:
    """Choose the IVF cluster count for *document_count*, or 0 below the IVF threshold."""
    if document_count < IVF_MIN_DOCS:
        return 0
    return min(4096, max(32, min(document_count // 128, int(round(1.6 * math.sqrt(document_count))))))


@njit(cache=True)
def _accumulate_cluster_sums(sample_vectors, cluster_labels, cluster_count):
    dimension_count = sample_vectors.shape[1]
    cluster_sums = np.zeros((cluster_count, dimension_count), dtype=np.float64)
    for sample_index in range(len(cluster_labels)):
        cluster_index = cluster_labels[sample_index]
        for dim in range(dimension_count):
            cluster_sums[cluster_index, dim] += np.float64(sample_vectors[sample_index, dim])
    return cluster_sums


@njit(cache=True)
def _compute_centroid_alignments(unit_vectors, unit_centroids, cluster_labels):
    row_count = len(cluster_labels)
    dimension_count = unit_vectors.shape[1]
    alignments = np.empty(row_count, dtype=np.float64)
    for row_index in range(row_count):
        cluster_index = cluster_labels[row_index]
        dot = 0.0
        for dim in range(dimension_count):
            dot += unit_vectors[row_index, dim] * unit_centroids[cluster_index, dim]
        alignments[row_index] = dot
    return alignments


@njit(inline="always")
def _pack_block(
    rows, norms, sorted_order, sorted_alignments, scales_f64,
    packed_blocks, block_positions, block_lengths, block_bounds,
    block_index, order_start, valid_lanes,
):
    """Quantize up to 64 cluster rows into one transposed SIMD block and store cap bounds."""
    dimension_count = rows.shape[1]
    block_lengths[block_index] = np.uint8(valid_lanes)
    min_alignment = 1.0
    for lane in range(valid_lanes):
        order_index = order_start + lane
        row_index = sorted_order[order_index]
        block_positions[block_index, lane] = np.int32(row_index)
        alignment = sorted_alignments[order_index]
        if alignment < min_alignment:
            min_alignment = alignment
        inverse_norm = 1.0 / norms[row_index]
        for dim in range(dimension_count):
            quantized = np.rint((np.float64(rows[row_index, dim]) * inverse_norm) / scales_f64[dim])
            packed_blocks[block_index, dim, lane] = np.int8(
                127.0 if quantized > 127.0 else (-127.0 if quantized < -127.0 else quantized)
            )
    for lane in range(valid_lanes, PACKED_ROWS):
        block_positions[block_index, lane] = np.int32(-1)
        for dim in range(dimension_count):
            packed_blocks[block_index, dim, lane] = np.int8(0)
    clamped = -1.0 if min_alignment < -1.0 else (1.0 if min_alignment > 1.0 else min_alignment)
    # Widen the spherical-cap angle conservatively so float32 rounding never underestimates.
    cap_angle = min(math.pi, math.acos(clamped) + 1e-4)
    block_bounds[block_index, 0] = np.float32(math.cos(cap_angle))
    block_bounds[block_index, 1] = np.float32(math.sin(cap_angle))


@njit(inline="always")
def _pack_cluster(
    rows, norms, sorted_order, sorted_alignments, cluster_doc_offsets, cluster_block_offsets,
    scales_f64, packed_blocks, block_positions, block_lengths, block_bounds, cluster_index,
):
    doc_start = cluster_doc_offsets[cluster_index]
    doc_stop = cluster_doc_offsets[cluster_index + 1]
    if doc_start >= doc_stop:
        return
    first_block = cluster_block_offsets[cluster_index]
    cluster_size = doc_stop - doc_start
    blocks_in_cluster = (cluster_size + PACKED_ROWS - 1) // PACKED_ROWS
    for local_block in range(blocks_in_cluster):
        local_start = local_block * PACKED_ROWS
        valid_lanes = min(cluster_size, local_start + PACKED_ROWS) - local_start
        _pack_block(
            rows, norms, sorted_order, sorted_alignments, scales_f64,
            packed_blocks, block_positions, block_lengths, block_bounds,
            first_block + local_block, doc_start + local_start, valid_lanes,
        )


@njit(cache=True)
def _pack_clusters_serial(
    rows, norms, sorted_order, sorted_alignments, cluster_doc_offsets, cluster_block_offsets,
    scales_f64, packed_blocks, block_positions, block_lengths, block_bounds,
):
    for cluster_index in range(len(cluster_doc_offsets) - 1):
        _pack_cluster(
            rows, norms, sorted_order, sorted_alignments, cluster_doc_offsets, cluster_block_offsets,
            scales_f64, packed_blocks, block_positions, block_lengths, block_bounds, cluster_index,
        )


@njit(cache=True, parallel=True)
def _pack_clusters_parallel(
    rows, norms, sorted_order, sorted_alignments, cluster_doc_offsets, cluster_block_offsets,
    scales_f64, packed_blocks, block_positions, block_lengths, block_bounds,
):
    for cluster_index in prange(len(cluster_doc_offsets) - 1):
        _pack_cluster(
            rows, norms, sorted_order, sorted_alignments, cluster_doc_offsets, cluster_block_offsets,
            scales_f64, packed_blocks, block_positions, block_lengths, block_bounds, cluster_index,
        )


def _train_spherical_kmeans(sample_vectors: np.ndarray, cluster_count: int, iterations: int = 10) -> np.ndarray:
    rng = np.random.default_rng(0)
    sample_count = len(sample_vectors)
    centroids = np.ascontiguousarray(sample_vectors[rng.choice(sample_count, size=cluster_count, replace=False)])
    for _ in range(iterations):
        labels = np.argmax(sample_vectors @ centroids.T, axis=1)
        cluster_sums = _accumulate_cluster_sums(sample_vectors, labels, cluster_count)
        sum_norms = np.linalg.norm(cluster_sums, axis=1, keepdims=True)
        empty_clusters = (sum_norms[:, 0] <= 1e-12) | ~np.isfinite(sum_norms[:, 0])
        if empty_clusters.any():
            replacements = rng.choice(sample_count, size=int(empty_clusters.sum()), replace=False)
            cluster_sums[empty_clusters] = sample_vectors[replacements]
            sum_norms = np.linalg.norm(cluster_sums, axis=1, keepdims=True)
        centroids = np.ascontiguousarray((cluster_sums / sum_norms).astype(np.float32))
    return centroids


def _assign_documents_to_clusters(rows, norms, centroids, memory_budget):
    document_count, dimension_count = rows.shape
    centroid_norms = np.linalg.norm(centroids.astype(np.float64), axis=1)
    unit_centroids = np.ascontiguousarray(centroids.astype(np.float64) / centroid_norms[:, None])
    labels = np.empty(document_count, dtype=np.int32)
    alignments = np.empty(document_count, dtype=np.float64)
    chunk_rows = max(4096, memory_budget // (dimension_count * 8 + len(centroids) * 4 + 16))
    for start in range(0, document_count, chunk_rows):
        stop = min(document_count, start + chunk_rows)
        unit_chunk = np.ascontiguousarray(rows[start:stop].astype(np.float64) / norms[start:stop, None])
        chunk_labels = np.argmax(unit_chunk.astype(np.float32) @ centroids.T, axis=1).astype(np.int32)
        labels[start:stop] = chunk_labels
        alignments[start:stop] = _compute_centroid_alignments(unit_chunk, unit_centroids, chunk_labels)
    return labels, alignments


def _drop_empty_clusters(labels, centroids, cluster_count):
    counts = np.bincount(labels, minlength=cluster_count)
    non_empty = np.flatnonzero(counts > 0)
    if len(non_empty) == cluster_count:
        return labels, centroids, counts
    remap = np.empty(cluster_count, dtype=np.int32)
    remap[non_empty] = np.arange(len(non_empty), dtype=np.int32)
    return remap[labels], np.ascontiguousarray(centroids[non_empty]), counts[non_empty]


def build_ivf_files(rows, norms, coordinate_peaks, directory, memory_budget):
    """Build and persist memmapped IVF packed files in *directory*, returning all arrays."""
    document_count, dimension_count = rows.shape
    cluster_count = cluster_count_for_corpus(document_count)
    rng = np.random.default_rng(0)
    sample_count = min(document_count, max(32_768, cluster_count * 48))
    sample_indices = np.sort(rng.choice(document_count, size=sample_count, replace=False))
    sample_vectors = np.ascontiguousarray(
        (rows[sample_indices].astype(np.float64) / norms[sample_indices, None]).astype(np.float32)
    )

    centroids = _train_spherical_kmeans(sample_vectors, cluster_count)
    labels, alignments = _assign_documents_to_clusters(rows, norms, centroids, memory_budget)
    labels, centroids, counts = _drop_empty_clusters(labels, centroids, cluster_count)

    # Order within each cluster by descending alignment so outer blocks have tighter caps.
    sorted_order = np.lexsort((-alignments, labels))
    cluster_doc_offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=cluster_doc_offsets[1:])
    blocks_per_cluster = (counts + PACKED_ROWS - 1) // PACKED_ROWS
    cluster_block_offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(blocks_per_cluster, out=cluster_block_offsets[1:])
    total_blocks = int(cluster_block_offsets[-1])

    scales = np.maximum((coordinate_peaks / 127.0).astype(np.float32), np.finfo(np.float32).tiny)
    packed_blocks = np.lib.format.open_memmap(
        directory / "float-i8.npy", mode="w+", dtype=np.int8, shape=(total_blocks, dimension_count, PACKED_ROWS)
    )
    block_positions = np.lib.format.open_memmap(
        directory / "float-pos.npy", mode="w+", dtype=np.int32, shape=(total_blocks, PACKED_ROWS)
    )
    block_lengths = np.lib.format.open_memmap(
        directory / "float-blen.npy", mode="w+", dtype=np.uint8, shape=(total_blocks,)
    )
    block_bounds = np.lib.format.open_memmap(
        directory / "float-bounds.npy", mode="w+", dtype=np.float32, shape=(total_blocks, 2)
    )
    pack_fn = _pack_clusters_parallel if parallel_enabled(document_count * dimension_count, _PAR_PACK_OPS) else _pack_clusters_serial
    pack_fn(
        rows, norms, sorted_order, alignments[sorted_order], cluster_doc_offsets, cluster_block_offsets,
        scales.astype(np.float64), packed_blocks, block_positions, block_lengths, block_bounds,
    )
    np.save(directory / "float-scales.npy", scales)
    np.save(directory / "float-centroids.npy", centroids)
    np.save(directory / "float-clusters.npy", cluster_block_offsets)
    return packed_blocks, scales, block_positions, block_lengths, centroids, cluster_block_offsets, block_bounds
