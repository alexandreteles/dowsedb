"""Numba SIMD, Hamming, int4, cosine, and IVF vector search engine.

This subpackage implements in-memory and memory-mapped vector search across
five precisions (`binary`, `int4`, `int8`, `int16`, and `float`), including
transposed 64-lane SIMD int8 blocks and spherical e-means IVF clustering for
corpora with at least 4,096 documents.

## Modules

- `dowsedb.vector.matrix`: Matrix classes (`BinaryMatrix`, `Int4Matrix`,
  `Int8Matrix`, `Int16Matrix`, `FloatMatrix`), `MATRIX_CLASSES`, and SQLite
  workspace sizing (`workspace`).
- `dowsedb.vector.kernels`: Exact float64 cosine similarity, scaled dot
  products, int8/int16 quantization, L2 norms, and heap top-`k` helpers.
- `dowsedb.vector.hamming`: 64-bit SWAR popcount Hamming distance search
  kernels.
- `dowsedb.vector.int4`: 3-sigma clipped packed signed int4 quantization and
  cosine scoring kernels.
- `dowsedb.vector.packed`: 64-lane transposed int8-packed SIMD block scoring
  and batched block filtering kernels.
- `dowsedb.vector.ivf`: `IVFIndex` orchestration for exact spherical-cap
  pruning and approximate `nprobe` search.
- `dowsedb.vector.ivf_build`: Spherical e-means centroid training and
  clustered SIMD block file generation (`IVF_MIN_DOCS`, `build_ivf_files`).
- `dowsedb.vector.ivf_search`: Numba centroid scoring, spherical-cap mask
  construction, and batched exact/approximate IVF refinement kernels.
- `dowsedb.vector.parallel`: Container-aware CPU core detection
  (`available_cores`) and parallel dispatch gating (`parallel_enabled`).
"""
