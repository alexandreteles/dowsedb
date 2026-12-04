"""Pure-Numba IVF index construction, exact spherical-cap pruning, opt-in nprobe, and tiled batch search."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ._numba import PACKED_ROWS, cosine_similarities, parallel_enabled

IVF_MIN_DOCS = 4096
_F32_EPS = float(np.finfo(np.float32).eps)
_MIN_BATCH_BUDGET = 16 * 1024 * 1024
_QUERY_TILE_BYTES = 128 * 1024
_PAR_IVF_BLOCKS = 256
_PAR_SELECTED_BLOCKS = 128
_PAR_BATCH_BLOCKS = 64
_PAR_PACK_OPS = 2_000_000


def _ivf_cluster_count(count: int) -> int:
    if count < IVF_MIN_DOCS:
        return 0
    return min(4096, max(32, min(count // 128, int(round(1.6 * math.sqrt(count))))))


@njit(cache=True)
def _kmeans_accum(sample, labels, n_clusters):
    dim = sample.shape[1]
    sums = np.zeros((n_clusters, dim), dtype=np.float64)
    for i in range(len(labels)):
        c = labels[i]
        for d in range(dim):
            sums[c, d] += np.float64(sample[i, d])
    return sums


@njit(cache=True)
def _exact_aligns(unit64, c_unit64, labels):
    n = len(labels)
    dim = unit64.shape[1]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        c = labels[i]
        dot = 0.0
        for d in range(dim):
            dot += unit64[i, d] * c_unit64[c, d]
        out[i] = dot
    return out


@njit(cache=True)
def _pack_one_block(
    rows, norms, order, sorted_aligns, scales64,
    packed, block_pos, block_len, block_bounds, b, base_idx, blen,
):
    dim = rows.shape[1]
    block_len[b] = np.uint8(blen)
    cmin = 1.0
    for lane in range(blen):
        idx = base_idx + lane
        pos = order[idx]
        block_pos[b, lane] = np.int32(pos)
        al = sorted_aligns[idx]
        if al < cmin:
            cmin = al
        inv_n = 1.0 / norms[pos]
        for d in range(dim):
            q = np.rint((np.float64(rows[pos, d]) * inv_n) / scales64[d])
            packed[b, d, lane] = np.int8(127.0 if q > 127.0 else (-127.0 if q < -127.0 else q))
    for lane in range(blen, PACKED_ROWS):
        block_pos[b, lane] = np.int32(-1)
        for d in range(dim):
            packed[b, d, lane] = np.int8(0)
    clamped = -1.0 if cmin < -1.0 else (1.0 if cmin > 1.0 else cmin)
    beta = min(math.pi, math.acos(clamped) + 1e-4)
    block_bounds[b, 0] = np.float32(math.cos(beta))
    block_bounds[b, 1] = np.float32(math.sin(beta))


@njit(cache=True)
def _pack_cluster_range(
    rows, norms, order, sorted_aligns, offsets, cbo, scales64,
    packed, block_pos, block_len, block_bounds, c,
):
    s = offsets[c]
    e = offsets[c + 1]
    if s >= e:
        return
    b0 = cbo[c]
    n_c = e - s
    nb = (n_c + PACKED_ROWS - 1) // PACKED_ROWS
    for bi in range(nb):
        lo = bi * PACKED_ROWS
        blen = min(n_c, lo + PACKED_ROWS) - lo
        _pack_one_block(
            rows, norms, order, sorted_aligns, scales64,
            packed, block_pos, block_len, block_bounds, b0 + bi, s + lo, blen,
        )


@njit(cache=True)
def _pack_ivf_ser(
    rows, norms, order, sorted_aligns, offsets, cbo, scales64,
    packed, block_pos, block_len, block_bounds,
):
    for c in range(len(offsets) - 1):
        _pack_cluster_range(
            rows, norms, order, sorted_aligns, offsets, cbo, scales64,
            packed, block_pos, block_len, block_bounds, c,
        )


@njit(cache=True, parallel=True)
def _pack_ivf_par(
    rows, norms, order, sorted_aligns, offsets, cbo, scales64,
    packed, block_pos, block_len, block_bounds,
):
    for c in prange(len(offsets) - 1):
        _pack_cluster_range(
            rows, norms, order, sorted_aligns, offsets, cbo, scales64,
            packed, block_pos, block_len, block_bounds, c,
        )


@njit(cache=True)
def _minheap_f32_sift(scores, pos, size, i):
    """Min-heap on float32 scores so the smallest kept estimate sits at root 0."""
    while True:
        left = 2 * i + 1
        if left >= size:
            break
        small = left
        right = left + 1
        if right < size and scores[right] < scores[left]:
            small = right
        if scores[small] < scores[i]:
            scores[i], scores[small] = scores[small], scores[i]
            pos[i], pos[small] = pos[small], pos[i]
            i = small
        else:
            break


@njit(cache=True)
def _minheap_f64_sift(scores, pos, size, i):
    """Min-heap on (score, -pos) so worst score (or largest pos on tie) sits at root 0."""
    while True:
        left = 2 * i + 1
        if left >= size:
            break
        worst = left
        right = left + 1
        if right < size:
            if scores[right] < scores[left] or (scores[right] == scores[left] and pos[right] > pos[left]):
                worst = right
        if scores[worst] < scores[i] or (scores[worst] == scores[i] and pos[worst] > pos[i]):
            scores[i], scores[worst] = scores[worst], scores[i]
            pos[i], pos[worst] = pos[worst], pos[i]
            i = worst
        else:
            break


@njit(cache=True)
def _dot_cosine_f64(rows, norms, q64, q_norm, r):
    denom = norms[r] * q_norm
    if denom <= 0.0 or not np.isfinite(denom):
        return -np.inf
    dot = 0.0
    for d in range(len(q64)):
        dot += np.float64(rows[r, d]) * q64[d]
    return max(-1.0, min(1.0, dot / denom))


@njit(cache=True)
def _heapsort_f64_desc(out_scores, out_pos, got):
    for end in range(got - 1, 0, -1):
        out_scores[0], out_scores[end] = out_scores[end], out_scores[0]
        out_pos[0], out_pos[end] = out_pos[end], out_pos[0]
        _minheap_f64_sift(out_scores, out_pos, end, 0)


@njit(cache=True)
def _exact_topk_into(rows, norms, q64, q_norm, cands, k, out_pos, out_scores):
    """Compute exact float64 cosine on sorted *cands* and write top-k descending (tie: ascending pos)."""
    nc = len(cands)
    if nc == 0 or k <= 0:
        return 0
    got = 0
    for i in range(nc):
        r = cands[i]
        sc = _dot_cosine_f64(rows, norms, q64, q_norm, r)
        if not np.isfinite(sc):
            continue
        if got < k:
            out_scores[got] = sc
            out_pos[got] = r
            got += 1
            if got == k:
                for idx in range(k // 2 - 1, -1, -1):
                    _minheap_f64_sift(out_scores, out_pos, k, idx)
        elif sc > out_scores[0] or (sc == out_scores[0] and r < out_pos[0]):
            out_scores[0] = sc
            out_pos[0] = r
            _minheap_f64_sift(out_scores, out_pos, k, 0)
    if got < k:
        for idx in range(got // 2 - 1, -1, -1):
            _minheap_f64_sift(out_scores, out_pos, got, idx)
    _heapsort_f64_desc(out_scores, out_pos, got)
    return got


@njit(cache=True)
def _centroid_sims_f64(centroids, c_norms, q_unit64):
    nc = len(centroids)
    dim = len(q_unit64)
    sims = np.empty(nc, dtype=np.float64)
    for c in range(nc):
        dot = 0.0
        for d in range(dim):
            dot += np.float64(centroids[c, d]) * q_unit64[d]
        s = dot / c_norms[c]
        sims[c] = -1.0 if s < -1.0 else (1.0 if s > 1.0 else s)
    return sims


@njit(inline="always", fastmath={"contract"})
def _score_block_into(packed, b, query, totals):
    dim = len(query)
    stop = dim // 4 * 4
    for lane in range(PACKED_ROWS):
        totals[lane] = np.float32(0.0)
    for d in range(0, stop, 4):
        q0, q1 = query[d], query[d + 1]
        q2, q3 = query[d + 2], query[d + 3]
        for lane in range(PACKED_ROWS):
            first = packed[b, d, lane] * q0 + packed[b, d + 1, lane] * q1
            second = packed[b, d + 2, lane] * q2 + packed[b, d + 3, lane] * q3
            totals[lane] += first + second
    for d in range(stop, dim):
        qv = query[d]
        for lane in range(PACKED_ROWS):
            totals[lane] += packed[b, d, lane] * qv


@njit(cache=True)
def _heap_push_f32(best_s, best_p, filled, k, val, pos):
    if filled < k:
        best_s[filled] = val
        best_p[filled] = pos
        filled += 1
        if filled == k:
            for j in range(k // 2 - 1, -1, -1):
                _minheap_f32_sift(best_s, best_p, k, j)
    elif val > best_s[0]:
        best_s[0] = val
        best_p[0] = pos
        _minheap_f32_sift(best_s, best_p, k, 0)
    return filled


@njit(cache=True)
def _seed_top_clusters(cbo, packed, block_pos, block_len, order, q_scaled, k):
    nc = len(order)
    seed_target = min(4, nc)
    best_s = np.empty(k, dtype=np.float32)
    best_p = np.empty(k, dtype=np.int32)
    totals = np.empty(PACKED_ROWS, dtype=np.float32)
    filled = 0
    seen = 0
    seed_end = 0
    for idx in range(nc):
        if idx >= seed_target and seen >= k:
            break
        seed_end = idx + 1
        c = order[idx]
        for b in range(cbo[c], cbo[c + 1]):
            _score_block_into(packed, b, q_scaled, totals)
            blen = int(block_len[b])
            seen += blen
            for lane in range(blen):
                filled = _heap_push_f32(best_s, best_p, filled, k, totals[lane], block_pos[b, lane])
    return best_p[:filled], seed_end


@njit(cache=True)
def _build_cap_mask(cbo, block_bounds, c_sims, order, seed_end, nb, tau, include_seed):
    keep = np.zeros(nb, dtype=np.uint8)
    rem_blocks = 0
    if include_seed:
        for idx in range(seed_end):
            c = order[idx]
            for b in range(cbo[c], cbo[c + 1]):
                keep[b] = np.uint8(1)
                rem_blocks += 1
    tau_safe = tau - 1e-5
    for idx in range(seed_end, len(order)):
        c = order[idx]
        s = c_sims[c]
        sin_q = math.sqrt(max(0.0, 1.0 - s * s))
        for b in range(cbo[c], cbo[c + 1]):
            cmin = float(block_bounds[b, 0])
            if s >= cmin or s * cmin + sin_q * float(block_bounds[b, 1]) >= tau_safe:
                keep[b] = np.uint8(1)
                rem_blocks += 1
    return keep, rem_blocks


@njit(cache=True)
def _ivf_seed_and_mask(
    centroids, c_norms, cbo, packed, block_pos, block_len, block_bounds,
    rows, norms, q64, q_norm, q_unit64, q_scaled, k, include_seed_in_keep,
):
    """Probe top clusters for an exact lower bound tau, then build a conservative block keep mask."""
    c_sims = _centroid_sims_f64(centroids, c_norms, q_unit64)
    order = np.argsort(-c_sims)
    seed_pos, seed_end = _seed_top_clusters(cbo, packed, block_pos, block_len, order, q_scaled, k)
    exact_seed = cosine_similarities(rows, norms, q64, q_norm, seed_pos)
    tau = float(exact_seed.min())
    keep, rem_blocks = _build_cap_mask(
        cbo, block_bounds, c_sims, order, seed_end, len(packed), tau, include_seed_in_keep
    )
    return tau, keep, rem_blocks, order[:seed_end]


@njit(cache=True, fastmath={"contract"})
def _packed_hit_blocks_ser(packed, keep, query, cutoff):
    nb = len(packed)
    dim = len(query)
    stop = dim // 4 * 4
    hits = np.zeros(nb, dtype=np.uint8)
    totals = np.empty(PACKED_ROWS, dtype=np.float32)
    for b in range(nb):
        if keep[b] == 0:
            continue
        for lane in range(PACKED_ROWS):
            totals[lane] = np.float32(0.0)
        for d in range(0, stop, 4):
            q0, q1 = query[d], query[d + 1]
            q2, q3 = query[d + 2], query[d + 3]
            for lane in range(PACKED_ROWS):
                first = packed[b, d, lane] * q0 + packed[b, d + 1, lane] * q1
                second = packed[b, d + 2, lane] * q2 + packed[b, d + 3, lane] * q3
                totals[lane] += first + second
        for d in range(stop, dim):
            qv = query[d]
            for lane in range(PACKED_ROWS):
                totals[lane] += packed[b, d, lane] * qv
        m = totals[0]
        for lane in range(1, PACKED_ROWS):
            if totals[lane] > m:
                m = totals[lane]
        if m >= cutoff:
            hits[b] = np.uint8(1)
    return hits


@njit(cache=True, fastmath={"contract"}, parallel=True)
def _packed_hit_blocks_par(packed, keep, query, cutoff):
    nb = len(packed)
    dim = len(query)
    stop = dim // 4 * 4
    hits = np.zeros(nb, dtype=np.uint8)
    for b in prange(nb):
        if keep[b] == 0:
            continue
        totals = np.zeros(PACKED_ROWS, dtype=np.float32)
        for d in range(0, stop, 4):
            q0, q1 = query[d], query[d + 1]
            q2, q3 = query[d + 2], query[d + 3]
            for lane in range(PACKED_ROWS):
                first = packed[b, d, lane] * q0 + packed[b, d + 1, lane] * q1
                second = packed[b, d + 2, lane] * q2 + packed[b, d + 3, lane] * q3
                totals[lane] += first + second
        for d in range(stop, dim):
            qv = query[d]
            for lane in range(PACKED_ROWS):
                totals[lane] += packed[b, d, lane] * qv
        m = totals[0]
        for lane in range(1, PACKED_ROWS):
            if totals[lane] > m:
                m = totals[lane]
        if m >= cutoff:
            hits[b] = np.uint8(1)
    return hits


@njit(cache=True, fastmath={"contract"})
def _collect_hit_candidates(packed, block_pos, block_len, hit_mask, query, cutoff):
    nb = len(hit_mask)
    totals = np.empty(PACKED_ROWS, dtype=np.float32)
    cands = np.empty(128, dtype=np.int32)
    cnt = 0
    for b in range(nb):
        if hit_mask[b] == 0:
            continue
        _score_block_into(packed, b, query, totals)
        blen = int(block_len[b])
        for lane in range(blen):
            if totals[lane] >= cutoff:
                if cnt == len(cands):
                    grown = np.empty(len(cands) * 2, dtype=np.int32)
                    grown[:cnt] = cands
                    cands = grown
                cands[cnt] = block_pos[b, lane]
                cnt += 1
    out = cands[:cnt]
    out.sort()
    return out


@njit(cache=True, fastmath={"contract"})
def _score_selected_ser(packed, block_len, block_ids, query):
    nb = len(block_ids)
    scores = np.zeros((nb, PACKED_ROWS), dtype=np.float32)
    bmax = np.full(nb, np.float32(-np.inf), dtype=np.float32)
    dim = len(query)
    stop = dim // 4 * 4
    for i in range(nb):
        b = block_ids[i]
        totals = scores[i]
        for d in range(0, stop, 4):
            q0, q1 = query[d], query[d + 1]
            q2, q3 = query[d + 2], query[d + 3]
            for lane in range(PACKED_ROWS):
                first = packed[b, d, lane] * q0 + packed[b, d + 1, lane] * q1
                second = packed[b, d + 2, lane] * q2 + packed[b, d + 3, lane] * q3
                totals[lane] += first + second
        for d in range(stop, dim):
            qv = query[d]
            for lane in range(PACKED_ROWS):
                totals[lane] += packed[b, d, lane] * qv
        blen = int(block_len[b])
        m = np.float32(-np.inf)
        for lane in range(blen):
            if totals[lane] > m:
                m = totals[lane]
        for lane in range(blen, PACKED_ROWS):
            totals[lane] = np.float32(-np.inf)
        bmax[i] = m
    return scores, bmax


@njit(cache=True, fastmath={"contract"}, parallel=True)
def _score_selected_par(packed, block_len, block_ids, query):
    nb = len(block_ids)
    scores = np.zeros((nb, PACKED_ROWS), dtype=np.float32)
    bmax = np.full(nb, np.float32(-np.inf), dtype=np.float32)
    dim = len(query)
    stop = dim // 4 * 4
    for i in prange(nb):
        b = block_ids[i]
        totals = scores[i]
        for d in range(0, stop, 4):
            q0, q1 = query[d], query[d + 1]
            q2, q3 = query[d + 2], query[d + 3]
            for lane in range(PACKED_ROWS):
                first = packed[b, d, lane] * q0 + packed[b, d + 1, lane] * q1
                second = packed[b, d + 2, lane] * q2 + packed[b, d + 3, lane] * q3
                totals[lane] += first + second
        for d in range(stop, dim):
            qv = query[d]
            for lane in range(PACKED_ROWS):
                totals[lane] += packed[b, d, lane] * qv
        blen = int(block_len[b])
        m = np.float32(-np.inf)
        for lane in range(blen):
            if totals[lane] > m:
                m = totals[lane]
        for lane in range(blen, PACKED_ROWS):
            totals[lane] = np.float32(-np.inf)
        bmax[i] = m
    return scores, bmax


@njit(cache=True)
def _all_selected_positions(block_pos, block_len, block_ids, total_pts):
    cands = np.empty(total_pts, dtype=np.int32)
    p = 0
    for i in range(len(block_ids)):
        b = block_ids[i]
        for lane in range(int(block_len[b])):
            cands[p] = block_pos[b, lane]
            p += 1
    cands.sort()
    return cands


@njit(cache=True)
def _approx_topk_positions(scores, bmax, block_pos, block_len, block_ids, k):
    best_s = np.empty(k, dtype=np.float32)
    best_p = np.empty(k, dtype=np.int32)
    filled = 0
    for i in range(len(block_ids)):
        if filled == k and bmax[i] <= best_s[0]:
            continue
        b = block_ids[i]
        for lane in range(int(block_len[b])):
            filled = _heap_push_f32(best_s, best_p, filled, k, scores[i, lane], block_pos[b, lane])
    return best_p[:filled]


@njit(cache=True)
def _filter_selected_candidates(scores, bmax, block_pos, block_len, block_ids, cutoff):
    cands = np.empty(128, dtype=np.int32)
    cnt = 0
    for i in range(len(block_ids)):
        if bmax[i] < cutoff:
            continue
        b = block_ids[i]
        for lane in range(int(block_len[b])):
            if scores[i, lane] >= cutoff:
                if cnt == len(cands):
                    grown = np.empty(len(cands) * 2, dtype=np.int32)
                    grown[:cnt] = cands
                    cands = grown
                cands[cnt] = block_pos[b, lane]
                cnt += 1
    out = cands[:cnt]
    out.sort()
    return out


@njit(cache=True)
def _select_approx_candidates(scores, bmax, block_pos, block_len, block_ids, rows, norms, q64, q_norm, margin, k):
    total_pts = 0
    for i in range(len(block_ids)):
        total_pts += int(block_len[block_ids[i]])
    if total_pts <= k:
        return _all_selected_positions(block_pos, block_len, block_ids, total_pts)
    top_pos = _approx_topk_positions(scores, bmax, block_pos, block_len, block_ids, k)
    tau = float(cosine_similarities(rows, norms, q64, q_norm, top_pos).min())
    cutoff = np.nextafter(np.float32(tau - margin), np.float32(-np.inf))
    return _filter_selected_candidates(scores, bmax, block_pos, block_len, block_ids, cutoff)


@njit(cache=True)
def _gather_cluster_blocks(cbo, clusters):
    nb = 0
    for idx in range(len(clusters)):
        c = clusters[idx]
        nb += cbo[c + 1] - cbo[c]
    blocks = np.empty(nb, dtype=np.int64)
    p = 0
    for idx in range(len(clusters)):
        c = clusters[idx]
        for b in range(cbo[c], cbo[c + 1]):
            blocks[p] = b
            p += 1
    blocks.sort()
    return blocks


@njit(cache=True)
def _ivf_approx_one_ser(
    centroids, c_norms, cbo, packed, block_pos, block_len,
    rows, norms, q64, q_norm, q_unit64, q_scaled, margin, k, nprobe, out_pos, out_scores,
):
    c_sims = _centroid_sims_f64(centroids, c_norms, q_unit64)
    order = np.argsort(-c_sims)[:min(nprobe, len(centroids))]
    blocks = _gather_cluster_blocks(cbo, order)
    scores, bmax = _score_selected_ser(packed, block_len, blocks, q_scaled)
    cands = _select_approx_candidates(scores, bmax, block_pos, block_len, blocks, rows, norms, q64, q_norm, margin, k)
    return _exact_topk_into(rows, norms, q64, q_norm, cands, k, out_pos, out_scores)


@njit(cache=True, parallel=True)
def _ivf_approx_batch_par(
    centroids, c_norms, cbo, packed, block_pos, block_len,
    rows, norms, q64s, q_norms, q_units, q_scaled, margins, k, nprobe,
):
    nq = len(q64s)
    out_pos = np.full((nq, k), -1, dtype=np.int32)
    out_scores = np.full((nq, k), -np.inf, dtype=np.float64)
    out_cnt = np.zeros(nq, dtype=np.int32)
    for qi in prange(nq):
        out_cnt[qi] = _ivf_approx_one_ser(
            centroids, c_norms, cbo, packed, block_pos, block_len,
            rows, norms, q64s[qi], q_norms[qi], q_units[qi], q_scaled[qi],
            margins[qi], k, nprobe, out_pos[qi], out_scores[qi],
        )
    return out_pos, out_scores, out_cnt


@njit(cache=True, parallel=True)
def _seed_batch_masks_par(
    centroids, c_norms, cbo, packed, block_pos, block_len, block_bounds,
    rows, norms, q64s, q_norms, q_units, q_scaled, margins, k,
):
    nq = len(q64s)
    nb = len(packed)
    keep = np.zeros((nq, nb), dtype=np.uint8)
    cutoffs = np.empty(nq, dtype=np.float32)
    for qi in prange(nq):
        tau, k_row, _, _ = _ivf_seed_and_mask(
            centroids, c_norms, cbo, packed, block_pos, block_len, block_bounds,
            rows, norms, q64s[qi], q_norms[qi], q_units[qi], q_scaled[qi], k, True,
        )
        keep[qi] = k_row
        cutoffs[qi] = np.nextafter(np.float32(tau - margins[qi]), np.float32(-np.inf))
    return keep, cutoffs


@njit(cache=True)
def _seed_batch_masks_ser(
    centroids, c_norms, cbo, packed, block_pos, block_len, block_bounds,
    rows, norms, q64s, q_norms, q_units, q_scaled, margins, k,
):
    nq = len(q64s)
    nb = len(packed)
    keep = np.zeros((nq, nb), dtype=np.uint8)
    cutoffs = np.empty(nq, dtype=np.float32)
    for qi in range(nq):
        tau, k_row, _, _ = _ivf_seed_and_mask(
            centroids, c_norms, cbo, packed, block_pos, block_len, block_bounds,
            rows, norms, q64s[qi], q_norms[qi], q_units[qi], q_scaled[qi], k, True,
        )
        keep[qi] = k_row
        cutoffs[qi] = np.nextafter(np.float32(tau - margins[qi]), np.float32(-np.inf))
    return keep, cutoffs


@njit(inline="always", fastmath={"contract"})
def _max64(totals):
    m = totals[0]
    for lane in range(1, PACKED_ROWS):
        if totals[lane] > m:
            m = totals[lane]
    return m


@njit(inline="always", fastmath={"contract"})
def _tile_quad_4q(packed, b, q_scaled, qi, k0, k1, k2, k3, t0, t1, t2, t3, cutoffs, hits):
    for lane in range(PACKED_ROWS):
        t0[lane] = np.float32(0.0)
        t1[lane] = np.float32(0.0)
        t2[lane] = np.float32(0.0)
        t3[lane] = np.float32(0.0)
    for d in range(q_scaled.shape[1]):
        q0, q1 = q_scaled[qi, d], q_scaled[qi + 1, d]
        q2, q3 = q_scaled[qi + 2, d], q_scaled[qi + 3, d]
        for lane in range(PACKED_ROWS):
            v = np.float32(packed[b, d, lane])
            t0[lane] += v * q0
            t1[lane] += v * q1
            t2[lane] += v * q2
            t3[lane] += v * q3
    if k0 and _max64(t0) >= cutoffs[qi]:
        hits[b, qi] = np.uint8(1)
    if k1 and _max64(t1) >= cutoffs[qi + 1]:
        hits[b, qi + 1] = np.uint8(1)
    if k2 and _max64(t2) >= cutoffs[qi + 2]:
        hits[b, qi + 2] = np.uint8(1)
    if k3 and _max64(t3) >= cutoffs[qi + 3]:
        hits[b, qi + 3] = np.uint8(1)


@njit(inline="always", fastmath={"contract"})
def _tile_single_q(packed, b, q_scaled, qi, t0, cutoffs, hits):
    dim = q_scaled.shape[1]
    stop = dim // 4 * 4
    for lane in range(PACKED_ROWS):
        t0[lane] = np.float32(0.0)
    for d in range(0, stop, 4):
        q0, q1 = q_scaled[qi, d], q_scaled[qi, d + 1]
        q2, q3 = q_scaled[qi, d + 2], q_scaled[qi, d + 3]
        for lane in range(PACKED_ROWS):
            first = packed[b, d, lane] * q0 + packed[b, d + 1, lane] * q1
            second = packed[b, d + 2, lane] * q2 + packed[b, d + 3, lane] * q3
            t0[lane] += first + second
    for d in range(stop, dim):
        qv = q_scaled[qi, d]
        for lane in range(PACKED_ROWS):
            t0[lane] += packed[b, d, lane] * qv
    if _max64(t0) >= cutoffs[qi]:
        hits[b, qi] = np.uint8(1)


@njit(inline="always", fastmath={"contract"})
def _tile_block_4q(packed, b, keep_bn, q_scaled, cutoffs, hits_bn, t0, t1, t2, t3):
    nq = len(q_scaled)
    q_stop = nq // 4 * 4
    for qi in range(0, q_stop, 4):
        k0, k1 = keep_bn[b, qi], keep_bn[b, qi + 1]
        k2, k3 = keep_bn[b, qi + 2], keep_bn[b, qi + 3]
        cnt = int(k0) + int(k1) + int(k2) + int(k3)
        if cnt == 0:
            continue
        if cnt >= 2:
            _tile_quad_4q(packed, b, q_scaled, qi, k0, k1, k2, k3, t0, t1, t2, t3, cutoffs, hits_bn)
        else:
            q_idx = qi + (0 if k0 else (1 if k1 else (2 if k2 else 3)))
            _tile_single_q(packed, b, q_scaled, q_idx, t0, cutoffs, hits_bn)
    for qi in range(q_stop, nq):
        if keep_bn[b, qi] != 0:
            _tile_single_q(packed, b, q_scaled, qi, t0, cutoffs, hits_bn)


@njit(cache=True, fastmath={"contract"})
def _batch_hit_blocks_ser(packed, keep_bn, q_scaled, cutoffs):
    nb = len(packed)
    hits_bn = np.zeros((nb, len(q_scaled)), dtype=np.uint8)
    t0 = np.empty(PACKED_ROWS, dtype=np.float32)
    t1 = np.empty(PACKED_ROWS, dtype=np.float32)
    t2 = np.empty(PACKED_ROWS, dtype=np.float32)
    t3 = np.empty(PACKED_ROWS, dtype=np.float32)
    for b in range(nb):
        _tile_block_4q(packed, b, keep_bn, q_scaled, cutoffs, hits_bn, t0, t1, t2, t3)
    return hits_bn


@njit(cache=True, fastmath={"contract"}, parallel=True)
def _batch_hit_blocks_par(packed, keep_bn, q_scaled, cutoffs):
    nb = len(packed)
    hits_bn = np.zeros((nb, len(q_scaled)), dtype=np.uint8)
    for b in prange(nb):
        t0 = np.empty(PACKED_ROWS, dtype=np.float32)
        t1 = np.empty(PACKED_ROWS, dtype=np.float32)
        t2 = np.empty(PACKED_ROWS, dtype=np.float32)
        t3 = np.empty(PACKED_ROWS, dtype=np.float32)
        _tile_block_4q(packed, b, keep_bn, q_scaled, cutoffs, hits_bn, t0, t1, t2, t3)
    return hits_bn


@njit(cache=True, parallel=True)
def _refine_batch_hits_par(packed, block_pos, block_len, hits, rows, norms, q64s, q_norms, q_scaled, cutoffs, k):
    nq = len(q64s)
    out_pos = np.full((nq, k), -1, dtype=np.int32)
    out_scores = np.full((nq, k), -np.inf, dtype=np.float64)
    out_cnt = np.zeros(nq, dtype=np.int32)
    for qi in prange(nq):
        cands = _collect_hit_candidates(packed, block_pos, block_len, hits[qi], q_scaled[qi], cutoffs[qi])
        out_cnt[qi] = _exact_topk_into(rows, norms, q64s[qi], q_norms[qi], cands, k, out_pos[qi], out_scores[qi])
    return out_pos, out_scores, out_cnt


@njit(cache=True)
def _refine_batch_hits_ser(packed, block_pos, block_len, hits, rows, norms, q64s, q_norms, q_scaled, cutoffs, k):
    nq = len(q64s)
    out_pos = np.full((nq, k), -1, dtype=np.int32)
    out_scores = np.full((nq, k), -np.inf, dtype=np.float64)
    out_cnt = np.zeros(nq, dtype=np.int32)
    for qi in range(nq):
        cands = _collect_hit_candidates(packed, block_pos, block_len, hits[qi], q_scaled[qi], cutoffs[qi])
        out_cnt[qi] = _exact_topk_into(rows, norms, q64s[qi], q_norms[qi], cands, k, out_pos[qi], out_scores[qi])
    return out_pos, out_scores, out_cnt


def _train_kmeans(sample: np.ndarray, n_clusters: int, iters: int = 10) -> np.ndarray:
    rng = np.random.default_rng(0)
    sample_n = len(sample)
    centroids = np.ascontiguousarray(sample[rng.choice(sample_n, size=n_clusters, replace=False)])
    for _ in range(iters):
        labels = np.argmax(sample @ centroids.T, axis=1)
        sums = _kmeans_accum(sample, labels, n_clusters)
        cn = np.linalg.norm(sums, axis=1, keepdims=True)
        empty = (cn[:, 0] <= 1e-12) | ~np.isfinite(cn[:, 0])
        if empty.any():
            sums[empty] = sample[rng.choice(sample_n, size=int(empty.sum()), replace=False)]
            cn = np.linalg.norm(sums, axis=1, keepdims=True)
        centroids = np.ascontiguousarray((sums / cn).astype(np.float32))
    return centroids


def _assign_all(rows, norms, centroids, budget):
    count, dim = rows.shape
    c_norms = np.linalg.norm(centroids.astype(np.float64), axis=1)
    c_unit64 = np.ascontiguousarray(centroids.astype(np.float64) / c_norms[:, None])
    labels = np.empty(count, dtype=np.int32)
    aligns = np.empty(count, dtype=np.float64)
    width = max(4096, budget // (dim * 8 + len(centroids) * 4 + 16))
    for start in range(0, count, width):
        stop = min(count, start + width)
        u64 = np.ascontiguousarray(rows[start:stop].astype(np.float64) / norms[start:stop, None])
        lbl = np.argmax(u64.astype(np.float32) @ centroids.T, axis=1).astype(np.int32)
        labels[start:stop] = lbl
        aligns[start:stop] = _exact_aligns(u64, c_unit64, lbl)
    return labels, aligns


class IVFIndex:
    """Clustered 8-bit packed float index supporting exact spherical-cap pruning and opt-in nprobe."""

    def __init__(self, packed, scales, block_pos, block_len, centroids, cbo, block_bounds):
        self.packed = packed
        self.scales = scales
        self.scales64 = scales.astype(np.float64)
        self.block_pos = block_pos
        self.block_len = block_len
        self.centroids = centroids
        self.c_norms = np.linalg.norm(centroids.astype(np.float64), axis=1)
        self.cbo = cbo
        self.block_bounds = block_bounds
        self.n_clusters = len(centroids)

    @classmethod
    def build(cls, rows, norms, peaks, directory, budget) -> "IVFIndex":
        count, dim = rows.shape
        n_clusters = _ivf_cluster_count(count)
        rng = np.random.default_rng(0)
        sample_n = min(count, max(32_768, n_clusters * 48))
        sample_idx = np.sort(rng.choice(count, size=sample_n, replace=False))
        sample = np.ascontiguousarray((rows[sample_idx].astype(np.float64) / norms[sample_idx, None]).astype(np.float32))

        centroids = _train_kmeans(sample, n_clusters)
        labels, aligns = _assign_all(rows, norms, centroids, budget)

        # Drop empty clusters so every stored cluster owns >= 1 block.
        counts = np.bincount(labels, minlength=n_clusters)
        non_empty = np.flatnonzero(counts > 0)
        if len(non_empty) < n_clusters:
            remap = np.empty(n_clusters, dtype=np.int32)
            remap[non_empty] = np.arange(len(non_empty), dtype=np.int32)
            labels = remap[labels]
            centroids = np.ascontiguousarray(centroids[non_empty])
            counts = counts[non_empty]

        order = np.lexsort((-aligns, labels))
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        block_counts = (counts + PACKED_ROWS - 1) // PACKED_ROWS
        cbo = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(block_counts, out=cbo[1:])
        total_blocks = int(cbo[-1])

        scales = np.maximum((peaks / 127.0).astype(np.float32), np.finfo(np.float32).tiny)
        packed = np.lib.format.open_memmap(
            directory / "float-i8.npy", mode="w+", dtype=np.int8, shape=(total_blocks, dim, PACKED_ROWS)
        )
        block_pos = np.lib.format.open_memmap(
            directory / "float-pos.npy", mode="w+", dtype=np.int32, shape=(total_blocks, PACKED_ROWS)
        )
        block_len = np.lib.format.open_memmap(
            directory / "float-blen.npy", mode="w+", dtype=np.uint8, shape=(total_blocks,)
        )
        block_bounds = np.lib.format.open_memmap(
            directory / "float-bounds.npy", mode="w+", dtype=np.float32, shape=(total_blocks, 2)
        )
        pack_fn = _pack_ivf_par if parallel_enabled(count * dim, _PAR_PACK_OPS) else _pack_ivf_ser
        pack_fn(
            rows, norms, order, aligns[order], offsets, cbo, scales.astype(np.float64),
            packed, block_pos, block_len, block_bounds,
        )
        np.save(directory / "float-scales.npy", scales)
        np.save(directory / "float-centroids.npy", centroids)
        np.save(directory / "float-clusters.npy", cbo)
        return cls(packed, scales, block_pos, block_len, centroids, cbo, block_bounds)

    @classmethod
    def open(cls, directory, open_array) -> "IVFIndex | None":
        if not (directory / "float-centroids.npy").exists():
            return None
        return cls(
            packed=open_array(directory / "float-i8.npy"),
            scales=np.load(directory / "float-scales.npy"),
            block_pos=open_array(directory / "float-pos.npy"),
            block_len=open_array(directory / "float-blen.npy"),
            centroids=np.load(directory / "float-centroids.npy"),
            cbo=np.load(directory / "float-clusters.npy"),
            block_bounds=open_array(directory / "float-bounds.npy"),
        )

    def _scale_query(self, q_unit64: np.ndarray) -> tuple[np.ndarray, float]:
        scaled = (q_unit64 * self.scales64).astype(np.float32)
        margin = 0.5 * float(np.abs(scaled).sum(dtype=np.float64)) + (len(scaled) + 8) * _F32_EPS
        return scaled, margin

    def candidates_exact_one(self, rows, norms, q64, q_norm: float, q_unit64, k: int) -> np.ndarray:
        scaled, margin = self._scale_query(q_unit64)
        tau, keep, rem_blocks, _ = _ivf_seed_and_mask(
            self.centroids, self.c_norms, self.cbo, self.packed, self.block_pos,
            self.block_len, self.block_bounds, rows, norms, q64, q_norm, q_unit64, scaled, k, True,
        )
        cutoff = np.nextafter(np.float32(tau - margin), np.float32(-np.inf))
        if parallel_enabled(rem_blocks, _PAR_IVF_BLOCKS):
            hits = _packed_hit_blocks_par(self.packed, keep, scaled, cutoff)
        else:
            hits = _packed_hit_blocks_ser(self.packed, keep, scaled, cutoff)
        return _collect_hit_candidates(self.packed, self.block_pos, self.block_len, hits, scaled, cutoff)

    def candidates_approx_one(self, rows, norms, q64, q_norm: float, q_unit64, k: int, nprobe: int) -> np.ndarray:
        if nprobe >= self.n_clusters:
            return self.candidates_exact_one(rows, norms, q64, q_norm, q_unit64, k)
        scaled, margin = self._scale_query(q_unit64)
        c_sims = _centroid_sims_f64(self.centroids, self.c_norms, q_unit64)
        order = np.argsort(-c_sims)[:nprobe]
        blocks = _gather_cluster_blocks(self.cbo, order)
        if parallel_enabled(len(blocks), _PAR_SELECTED_BLOCKS):
            scores, bmax = _score_selected_par(self.packed, self.block_len, blocks, scaled)
        else:
            scores, bmax = _score_selected_ser(self.packed, self.block_len, blocks, scaled)
        return _select_approx_candidates(
            scores, bmax, self.block_pos, self.block_len, blocks, rows, norms, q64, q_norm, margin, k
        )

    def _search_batch_approx(self, keys, rows, norms, q64s, q_norms, q_units, q_scaled, margins, k, nprobe):
        nq = len(q64s)
        if parallel_enabled(nq, 2):
            out_pos, out_scores, out_cnt = _ivf_approx_batch_par(
                self.centroids, self.c_norms, self.cbo, self.packed, self.block_pos, self.block_len,
                rows, norms, q64s, q_norms, q_units, q_scaled, margins, k, nprobe,
            )
        else:
            out_pos = np.full((nq, k), -1, dtype=np.int32)
            out_scores = np.full((nq, k), -np.inf, dtype=np.float64)
            out_cnt = np.zeros(nq, dtype=np.int32)
            for qi in range(nq):
                out_cnt[qi] = _ivf_approx_one_ser(
                    self.centroids, self.c_norms, self.cbo, self.packed, self.block_pos, self.block_len,
                    rows, norms, q64s[qi], q_norms[qi], q_units[qi], q_scaled[qi],
                    margins[qi], k, nprobe, out_pos[qi], out_scores[qi],
                )
        return [
            (keys[out_pos[qi, :out_cnt[qi]]].tolist(), out_scores[qi, :out_cnt[qi]].tolist())
            for qi in range(nq)
        ]

    def _search_batch_exact(self, keys, rows, norms, q64s, q_norms, q_units, q_scaled, margins, k, budget):
        nq = len(q64s)
        nb = len(self.packed)
        dim = q_scaled.shape[1]
        eff_budget = max(_MIN_BATCH_BUDGET, budget)
        mem_cap = eff_budget // max(1, nb * 2)
        cache_cap = _QUERY_TILE_BYTES // max(1, dim * 4)
        tile = min(nq, max(8, (min(mem_cap, cache_cap) // 4) * 4))
        results = []
        seed_fn = _seed_batch_masks_par if parallel_enabled(nq, 2) else _seed_batch_masks_ser
        hit_fn = _batch_hit_blocks_par if parallel_enabled(nb, _PAR_BATCH_BLOCKS) else _batch_hit_blocks_ser
        ref_fn = _refine_batch_hits_par if parallel_enabled(nq, 2) else _refine_batch_hits_ser
        for start in range(0, nq, tile):
            stop = min(nq, start + tile)
            keep, cutoffs = seed_fn(
                self.centroids, self.c_norms, self.cbo, self.packed, self.block_pos, self.block_len,
                self.block_bounds, rows, norms, q64s[start:stop], q_norms[start:stop],
                q_units[start:stop], q_scaled[start:stop], margins[start:stop], k,
            )
            keep_bn = np.ascontiguousarray(keep.T)
            hits_bn = hit_fn(self.packed, keep_bn, q_scaled[start:stop], cutoffs)
            hits = np.ascontiguousarray(hits_bn.T)
            out_pos, out_scores, out_cnt = ref_fn(
                self.packed, self.block_pos, self.block_len, hits, rows, norms,
                q64s[start:stop], q_norms[start:stop], q_scaled[start:stop], cutoffs, k,
            )
            for li in range(stop - start):
                cnt = int(out_cnt[li])
                results.append((keys[out_pos[li, :cnt]].tolist(), out_scores[li, :cnt].tolist()))
        return results

    def search_batch(self, keys, rows, norms, prepared, k: int, budget: int, nprobe: "int | None" = None):
        q64s = np.ascontiguousarray(np.stack([item[0] for item in prepared]))
        q_norms = np.array([item[1] for item in prepared], dtype=np.float64)
        q_units = np.ascontiguousarray(np.stack([item[2] for item in prepared]))
        q_scaled = np.ascontiguousarray((q_units * self.scales64[None, :]).astype(np.float32))
        margins = (
            0.5 * np.abs(q_scaled).sum(axis=1, dtype=np.float64) + (q_scaled.shape[1] + 8) * _F32_EPS
        )
        if nprobe is not None and nprobe < self.n_clusters:
            return self._search_batch_approx(keys, rows, norms, q64s, q_norms, q_units, q_scaled, margins, k, nprobe)
        return self._search_batch_exact(keys, rows, norms, q64s, q_norms, q_units, q_scaled, margins, k, budget)
