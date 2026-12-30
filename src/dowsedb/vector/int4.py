"""Packed signed int4 quantization and Numba cosine scoring kernels.

Each byte packs two signed 4-bit values in `[-7, 7]` offset by `+8` into
`uint8` nibbles (`lo` in bits `0..3`, `hi` in bits `4..7`). Quantization clips
at `min(max_abs, 3 * rms)` to limit outlier distortion.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .parallel import parallel_enabled

_PAR_INT4_OPS = 2_000_000
_PAR_INT4_QUANT_OPS = 250_000
_INT4_OFFSET = np.int32(8)
_INT4_MASK = np.uint8(0x0F)


@njit(inline="always")
def _quantize_int4_row(rows, out, row_index):
    dimension_count = rows.shape[1]
    byte_count = (dimension_count + 1) // 2
    max_abs = 0.0
    squared_sum = 0.0
    for dim in range(dimension_count):
        component = np.float64(rows[row_index, dim])
        abs_val = -component if component < 0.0 else component
        if abs_val > max_abs:
            max_abs = abs_val
        squared_sum += component * component
    if max_abs == 0.0 or not np.isfinite(max_abs) or not np.isfinite(squared_sum):
        for byte_index in range(byte_count):
            out[row_index, byte_index] = np.uint8(0x88)
        return
    rms = np.sqrt(squared_sum / np.float64(dimension_count))
    bound = 3.0 * rms
    if max_abs < bound:
        bound = max_abs
    scale = 7.0 / bound
    for byte_index in range(byte_count):
        even_dim = byte_index * 2
        scaled_lo = np.rint(np.float64(rows[row_index, even_dim]) * scale)
        clamped_lo = 7.0 if scaled_lo > 7.0 else (-7.0 if scaled_lo < -7.0 else scaled_lo)
        lo_nibble = np.uint8(np.int32(clamped_lo) + _INT4_OFFSET)
        odd_dim = even_dim + 1
        if odd_dim < dimension_count:
            scaled_hi = np.rint(np.float64(rows[row_index, odd_dim]) * scale)
            clamped_hi = 7.0 if scaled_hi > 7.0 else (-7.0 if scaled_hi < -7.0 else scaled_hi)
            hi_nibble = np.uint8(np.int32(clamped_hi) + _INT4_OFFSET)
        else:
            hi_nibble = np.uint8(_INT4_OFFSET)
        out[row_index, byte_index] = lo_nibble | (hi_nibble << np.uint8(4))


@njit(cache=True)
def _quantize_int4_batch_serial(rows):
    byte_count = (rows.shape[1] + 1) // 2
    out = np.empty((len(rows), byte_count), dtype=np.uint8)
    for row_index in range(len(rows)):
        _quantize_int4_row(rows, out, row_index)
    return out


@njit(cache=True, parallel=True)
def _quantize_int4_batch_parallel(rows):
    byte_count = (rows.shape[1] + 1) // 2
    out = np.empty((len(rows), byte_count), dtype=np.uint8)
    for row_index in prange(len(rows)):
        _quantize_int4_row(rows, out, row_index)
    return out


def quantize_int4_batch(rows: np.ndarray) -> np.ndarray:
    """Quantize a 2-D float vector batch into packed signed int4 bytes.

    Dispatches across CPU cores when `rows.size` meets the parallel threshold.

    Args:
        rows (numpy.ndarray): 2-D numeric array of shape `(N, dim)`.

    Returns:
        numpy.ndarray: Packed `uint8` array of shape `(N, (dim + 1) // 2)`.
    """
    if parallel_enabled(rows.size, _PAR_INT4_QUANT_OPS):
        return _quantize_int4_batch_parallel(rows)
    return _quantize_int4_batch_serial(rows)


@njit(cache=True)
def quantize_int4(vector: np.ndarray) -> np.ndarray:
    """Quantize one finite vector into packed signed int4 `[-7, 7]`.

    Uses `bound = min(max_abs, 3 * rms)` so outlier coordinates do not collapse
    normal coordinates to zero. Odd dimensions pad the trailing high nibble
    with zero (stored as `8`).

    Args:
        vector (numpy.ndarray): 1-D numeric vector of length `dim`.

    Returns:
        numpy.ndarray: Packed `uint8` array of length `(dim + 1) // 2`.
    """
    dimension_count = len(vector)
    byte_count = (dimension_count + 1) // 2
    packed = np.empty(byte_count, dtype=np.uint8)
    max_abs = 0.0
    squared_sum = 0.0
    for dim in range(dimension_count):
        component = np.float64(vector[dim])
        abs_val = -component if component < 0.0 else component
        if abs_val > max_abs:
            max_abs = abs_val
        squared_sum += component * component
    if max_abs == 0.0 or not np.isfinite(max_abs) or not np.isfinite(squared_sum):
        for byte_index in range(byte_count):
            packed[byte_index] = np.uint8(0x88)
        return packed

    rms = np.sqrt(squared_sum / np.float64(dimension_count))
    bound = 3.0 * rms
    if max_abs < bound:
        bound = max_abs
    scale = 7.0 / bound

    for byte_index in range(byte_count):
        even_dim = byte_index * 2
        scaled_lo = np.rint(np.float64(vector[even_dim]) * scale)
        clamped_lo = 7.0 if scaled_lo > 7.0 else (-7.0 if scaled_lo < -7.0 else scaled_lo)
        lo_nibble = np.uint8(np.int32(clamped_lo) + _INT4_OFFSET)

        odd_dim = even_dim + 1
        if odd_dim < dimension_count:
            scaled_hi = np.rint(np.float64(vector[odd_dim]) * scale)
            clamped_hi = 7.0 if scaled_hi > 7.0 else (-7.0 if scaled_hi < -7.0 else scaled_hi)
            hi_nibble = np.uint8(np.int32(clamped_hi) + _INT4_OFFSET)
        else:
            hi_nibble = np.uint8(_INT4_OFFSET)
        packed[byte_index] = lo_nibble | (hi_nibble << np.uint8(4))
    return packed


@njit(cache=True)
def unpack_int4_vector(packed_bytes: np.ndarray) -> np.ndarray:
    """Unpack a 1-D packed `uint8` int4 vector into signed `float64` values.

    Args:
        packed_bytes (numpy.ndarray): 1-D `uint8` packed vector of length `B`.

    Returns:
        numpy.ndarray: 1-D `float64` array of length `2 * B`.
    """
    byte_count = len(packed_bytes)
    values = np.empty(byte_count * 2, dtype=np.float64)
    for byte_index in range(byte_count):
        packed = packed_bytes[byte_index]
        values[byte_index * 2] = np.float64(np.int32(packed & _INT4_MASK) - _INT4_OFFSET)
        values[byte_index * 2 + 1] = np.float64(
            np.int32((packed >> np.uint8(4)) & _INT4_MASK) - _INT4_OFFSET
        )
    return values


@njit(cache=True)
def unpack_int4_rows_f32(packed_rows: np.ndarray) -> np.ndarray:
    """Unpack a 2-D packed `uint8` int4 matrix into `float32` rows.

    Args:
        packed_rows (numpy.ndarray): 2-D `uint8` array of shape `(N, B)`.

    Returns:
        numpy.ndarray: 2-D `float32` array of shape `(N, 2 * B)`.
    """
    row_count, byte_count = packed_rows.shape
    values = np.empty((row_count, byte_count * 2), dtype=np.float32)
    for row_index in range(row_count):
        for byte_index in range(byte_count):
            packed = packed_rows[row_index, byte_index]
            values[row_index, byte_index * 2] = np.float32(
                np.int32(packed & _INT4_MASK) - _INT4_OFFSET
            )
            values[row_index, byte_index * 2 + 1] = np.float32(
                np.int32((packed >> np.uint8(4)) & _INT4_MASK) - _INT4_OFFSET
            )
    return values


@njit(cache=True)
def _int4_row_norms_serial(packed_rows):
    row_count, byte_count = packed_rows.shape
    norms = np.empty(row_count, dtype=np.float64)
    for row_index in range(row_count):
        squared_sum = 0.0
        for byte_index in range(byte_count):
            packed = packed_rows[row_index, byte_index]
            lo = np.float64(np.int32(packed & _INT4_MASK) - _INT4_OFFSET)
            hi = np.float64(np.int32((packed >> np.uint8(4)) & _INT4_MASK) - _INT4_OFFSET)
            squared_sum += lo * lo + hi * hi
        norms[row_index] = np.sqrt(squared_sum)
    return norms


@njit(cache=True, parallel=True)
def _int4_row_norms_parallel(packed_rows):
    row_count, byte_count = packed_rows.shape
    norms = np.empty(row_count, dtype=np.float64)
    for row_index in prange(row_count):
        squared_sum = 0.0
        for byte_index in range(byte_count):
            packed = packed_rows[row_index, byte_index]
            lo = np.float64(np.int32(packed & _INT4_MASK) - _INT4_OFFSET)
            hi = np.float64(np.int32((packed >> np.uint8(4)) & _INT4_MASK) - _INT4_OFFSET)
            squared_sum += lo * lo + hi * hi
        norms[row_index] = np.sqrt(squared_sum)
    return norms


def int4_row_norms(packed_rows: np.ndarray) -> np.ndarray:
    """Compute exact `float64` L2 norms for each packed int4 row.

    Args:
        packed_rows (numpy.ndarray): 2-D `uint8` array of shape `(N, B)`.

    Returns:
        numpy.ndarray: 1-D `float64` array of length `N`.
    """
    if parallel_enabled(packed_rows.shape[0] * packed_rows.shape[1] * 2, _PAR_INT4_OPS):
        return _int4_row_norms_parallel(packed_rows)
    return _int4_row_norms_serial(packed_rows)


@njit(cache=True, fastmath={"reassoc", "contract"})
def _dot_int4_scaled_serial(packed_rows, inverse_norms, query_f32):
    row_count, byte_count = packed_rows.shape
    scores = np.empty(row_count, dtype=np.float32)
    for row_index in range(row_count):
        scale = inverse_norms[row_index]
        if scale == 0.0:
            scores[row_index] = np.float32(-np.inf)
            continue
        dot = np.float32(0.0)
        for byte_index in range(byte_count):
            packed = packed_rows[row_index, byte_index]
            lo = np.float32(np.int32(packed & _INT4_MASK) - _INT4_OFFSET)
            hi = np.float32(np.int32((packed >> np.uint8(4)) & _INT4_MASK) - _INT4_OFFSET)
            dot += lo * query_f32[byte_index * 2] + hi * query_f32[byte_index * 2 + 1]
        scores[row_index] = dot * scale
    return scores


@njit(cache=True, fastmath={"reassoc", "contract"}, parallel=True)
def _dot_int4_scaled_parallel(packed_rows, inverse_norms, query_f32):
    row_count, byte_count = packed_rows.shape
    scores = np.empty(row_count, dtype=np.float32)
    for row_index in prange(row_count):
        scale = inverse_norms[row_index]
        if scale == 0.0:
            scores[row_index] = np.float32(-np.inf)
            continue
        dot = np.float32(0.0)
        for byte_index in range(byte_count):
            packed = packed_rows[row_index, byte_index]
            lo = np.float32(np.int32(packed & _INT4_MASK) - _INT4_OFFSET)
            hi = np.float32(np.int32((packed >> np.uint8(4)) & _INT4_MASK) - _INT4_OFFSET)
            dot += lo * query_f32[byte_index * 2] + hi * query_f32[byte_index * 2 + 1]
        scores[row_index] = dot * scale
    return scores


def dot_int4_scaled(
    packed_rows: np.ndarray, inverse_norms: np.ndarray, query_f32: np.ndarray
) -> np.ndarray:
    """Compute `float32` inverse-norm-scaled dot products over packed int4 rows.

    Args:
        packed_rows (numpy.ndarray): 2-D `uint8` array of shape `(N, B)`.
        inverse_norms (numpy.ndarray): 1-D `float32` reciprocal row norms (`0.0`
            for zero rows).
        query_f32 (numpy.ndarray): 1-D `float32` unit query of length `2 * B`.

    Returns:
        numpy.ndarray: 1-D `float32` approximate cosine scores (`-inf` for zero
            rows).
    """
    if parallel_enabled(packed_rows.shape[0] * packed_rows.shape[1] * 2, _PAR_INT4_OPS):
        return _dot_int4_scaled_parallel(packed_rows, inverse_norms, query_f32)
    return _dot_int4_scaled_serial(packed_rows, inverse_norms, query_f32)


@njit(cache=True)
def cosine_int4_similarities(
    packed_rows: np.ndarray,
    norms: np.ndarray,
    query_f64: np.ndarray,
    query_norm: float,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact `float64` cosine similarities for packed int4 rows.

    Args:
        packed_rows (numpy.ndarray): 2-D `uint8` array of shape `(N, B)`.
        norms (numpy.ndarray): 1-D `float64` L2 row norms of length `N`.
        query_f64 (numpy.ndarray): 1-D unpacked `float64` query of length
            `2 * B`.
        query_norm (float): L2 norm of `query_f64`.
        positions (numpy.ndarray | None): Optional 1-D row indices to evaluate.
            When `None`, scores all `N` rows.

    Returns:
        numpy.ndarray: 1-D `float64` cosine similarities clamped to `[-1, 1]`,
            or `-inf` for zero/invalid rows or queries.
    """
    count = len(packed_rows) if positions is None else len(positions)
    byte_count = packed_rows.shape[1]
    scores = np.full(count, -np.inf, dtype=np.float64)
    if query_norm <= 0.0 or not np.isfinite(query_norm):
        return scores
    for index in range(count):
        row_index = index if positions is None else positions[index]
        denominator = norms[row_index] * query_norm
        if denominator <= 0.0 or not np.isfinite(denominator):
            continue
        dot = 0.0
        for byte_index in range(byte_count):
            packed = packed_rows[row_index, byte_index]
            lo = np.float64(np.int32(packed & _INT4_MASK) - _INT4_OFFSET)
            hi = np.float64(np.int32((packed >> np.uint8(4)) & _INT4_MASK) - _INT4_OFFSET)
            dot += lo * query_f64[byte_index * 2] + hi * query_f64[byte_index * 2 + 1]
        cosine = dot / denominator
        scores[index] = -1.0 if cosine < -1.0 else (1.0 if cosine > 1.0 else cosine)
    return scores
