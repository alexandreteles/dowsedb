"""Interactive and batch search orchestration across lexical, semantic, and hybrid modes.

This module implements `search_one` and `batch_search`, keeping option
validation, reranking, score preservation, and tie-breaking consistent across
interactive and batch workflows.
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

from ..models import Run, SearchResult
from ..storage.sqlite import documents_for_rowids, rowids_for_ids
from ..vector.matrix import workspace
from .lexical import lexical_rank, materialize_results, reciprocal_rank_fusion
from .precision import (
    SCORE_FIELD,
    normalize_precision,
    normalize_rerank,
    score_value,
    supplied_query_vectors,
    validate_nprobe,
)
from .queries import (
    iter_batch_query_inputs,
    require_vector_dim,
    resolve_query_blob,
    resolve_query_ids,
    resolve_query_vectors,
    stream_candidate_scores,
)

if TYPE_CHECKING:
    from ..core import Index


def _validate_search_limits(
    top_k: int,
    rerank_depth: int,
    candidate_limit: int,
    rrf_k: int,
    mode: str,
    rerank_with: str | None,
) -> None:
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if rerank_with and rerank_depth < 0:
        raise ValueError("rerank_depth must be non-negative")
    if mode == "hybrid":
        if candidate_limit < 0:
            raise ValueError("candidate_limit must be non-negative")
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")


def search_one(
    index: Index,
    query: str,
    *,
    mode: str = "lexical",
    top_k: int = 10,
    rerank: bool | str = False,
    precision: str = "binary",
    rerank_depth: int = 200,
    candidate_limit: int = 50,
    rrf_k: int = 60,
    raw: bool = False,
    query_embedding: Any = None,
    nprobe: int | None = None,
    fuzzy: bool | int = False,
    prefix: bool = False,
    language: str | None = None,
) -> list[SearchResult]:
    """Run one interactive search query against `index`.

    Args:
        index (Index): Open `dowsedb.core.Index` instance.
        query (str): Query text.
        mode (str): Retrieval mode: `"lexical"`, `"semantic"`, or `"hybrid"`.
        top_k (int): Non-negative maximum number of hits to return.
        rerank (bool | str): Second-stage vector reranking precision (`False`,
            `True` for `"int16"`, or a precision name).
        precision (str): First-stage vector precision for semantic and hybrid
            modes (`"binary"`, `"int4"`, `"int8"`, `"int16"`, or `"float"`).
        rerank_depth (int): Non-negative number of first-stage candidates to
            rerank.
        candidate_limit (int): Non-negative number of hits per branch in
            hybrid fusion.
        rrf_k (int): Positive Reciprocal Rank Fusion smoothing constant.
        raw (bool): Interpret `query` as Tantivy query syntax.
        query_embedding (Any): Optional 1-D finite float query vector.
        nprobe (int | None): Optional positive IVF cluster probe count for
            approximate `int16` or `float` search.
        fuzzy (bool | int): Lexical Levenshtein edit distance (`False`/`0`,
            `True`/`1`, or `2`).
        prefix (bool): Enable lexical prefix matching on word fields.
        language (str | None): Optional query language hint.

    Returns:
        list[SearchResult]: Ranked search results with document payloads.

    Raises:
        ValueError: If any search parameter or `query_embedding` is invalid,
            or if `rerank` equals `precision` in semantic mode.
        RuntimeError: If a required document vector index or query encoder is
            missing.
        sqlite3.OperationalError: If vector dimensions do not match.
    """
    rerank_with = normalize_rerank(rerank)
    nprobe = validate_nprobe(nprobe)
    _validate_search_limits(top_k, rerank_depth, candidate_limit, rrf_k, mode, rerank_with)
    vectors = supplied_query_vectors(query_embedding, mode, rerank_with)

    if mode == "lexical":
        base_limit = rerank_depth if rerank_with else top_k
        ranked = lexical_rank(
            index.conn,
            index._lexical,
            index._decode_payload,
            query,
            limit=base_limit,
            raw=raw,
            fuzzy=fuzzy,
            prefix=prefix,
            language=language,
            committed=index._committed_read,
        )
        if rerank_with:
            ranked = _rerank_vector_candidates(
                index, ranked, rerank_with, limit=top_k, query_text=query, vectors=vectors
            )
    elif mode == "semantic":
        ranked = _semantic_rank(
            index,
            query_text=query,
            vectors=vectors,
            limit=top_k,
            precision=normalize_precision(precision),
            rerank=rerank_with,
            rerank_depth=rerank_depth,
            nprobe=nprobe,
        )
    elif mode == "hybrid":
        lexical = lexical_rank(
            index.conn,
            index._lexical,
            index._decode_payload,
            query,
            limit=candidate_limit,
            raw=raw,
            fuzzy=fuzzy,
            prefix=prefix,
            language=language,
            committed=index._committed_read,
        )
        semantic = _semantic_rank(
            index,
            query_text=query,
            vectors=vectors,
            limit=candidate_limit,
            precision=normalize_precision(precision),
            rerank=rerank_with,
            rerank_depth=rerank_depth,
            nprobe=nprobe,
        )
        ranked = reciprocal_rank_fusion(lexical, semantic, rrf_k)
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'lexical', 'semantic', or 'hybrid'.")

    return materialize_results(index.conn, index._decode_payload, ranked, top_k)


def batch_search(
    index: Index,
    queries: str | list[str] | None = None,
    *,
    mode: str = "lexical",
    top_k: int = 10,
    rerank: bool | str = False,
    precision: str = "binary",
    rerank_depth: int = 200,
    candidate_limit: int = 50,
    rrf_k: int = 60,
    raw: bool = False,
    include_documents: bool = True,
    nprobe: int | None = None,
    fuzzy: bool | int = False,
    prefix: bool = False,
    language: str | None = None,
) -> Run:
    """Run stored queries in batch against `index` and return a `Run`.

    Uses compatible stored query vectors before calling the attached model.
    Committed semantic batch searches use tiled matrix and IVF kernels.

    Args:
        index (Index): Open `dowsedb.core.Index` instance.
        queries (str | list[str] | None): Single query ID, list of query IDs,
            or `None` to run every stored query.
        mode (str): Retrieval mode: `"lexical"`, `"semantic"`, or `"hybrid"`.
        top_k (int): Non-negative maximum number of hits per query.
        rerank (bool | str): Second-stage vector reranking precision (`False`,
            `True` for `"int16"`, or a precision name).
        precision (str): First-stage vector precision for semantic and hybrid
            modes.
        rerank_depth (int): Non-negative number of first-stage candidates to
            rerank.
        candidate_limit (int): Non-negative number of hits per branch in
            hybrid fusion.
        rrf_k (int): Positive Reciprocal Rank Fusion smoothing constant.
        raw (bool): Interpret stored query text as Tantivy query syntax.
        include_documents (bool): Include decoded `document` dicts on each
            `SearchResult`.
        nprobe (int | None): Optional positive IVF cluster probe count for
            approximate `int16` or `float` search.
        fuzzy (bool | int): Lexical Levenshtein edit distance (`False`/`0`,
            `True`/`1`, or `2`).
        prefix (bool): Enable lexical prefix matching on word fields.
        language (str | None): Optional query language hint.

    Returns:
        Run: Mapping `{query_id: [SearchResult, ...]}`.

    Raises:
        ValueError: If any search parameter is invalid, a stored query lacks
            required text or vectors, or `rerank` equals `precision` in
            semantic mode.
        RuntimeError: If a required document vector index or query encoder is
            missing.
        sqlite3.OperationalError: If vector dimensions do not match.
    """
    rerank_with = normalize_rerank(rerank)
    nprobe = validate_nprobe(nprobe)
    if mode not in ("lexical", "semantic", "hybrid"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'lexical', 'semantic', or 'hybrid'.")
    _validate_search_limits(top_k, rerank_depth, candidate_limit, rrf_k, mode, rerank_with)

    resolved_precision = normalize_precision(precision) if mode in ("semantic", "hybrid") else None
    query_ids = resolve_query_ids(queries, index.queries)
    run = Run()
    description = f"batch_search(mode={mode!r}, rerank={rerank_with!r})"
    dense_options = {
        "precision": resolved_precision,
        "rerank": rerank_with,
        "rerank_depth": rerank_depth,
        "nprobe": nprobe,
    }
    needed_precisions = (
        {resolved_precision, rerank_with} - {None} if mode in ("semantic", "hybrid") else set()
    )
    inputs = iter_batch_query_inputs(
        index.conn,
        index._model,
        index._decode_payload,
        query_ids,
        needed_precisions,
        need_text=mode != "semantic",
    )
    inputs = tqdm(inputs, total=len(query_ids), desc=description, unit="queries")

    if mode == "semantic":
        return _semantic_batch(index, inputs, top_k, include_documents, dense_options)

    for query_id, query_text, query_vectors in inputs:
        ranked = _batch_rank_one(
            index,
            mode,
            query_id,
            query_text,
            query_vectors,
            top_k=top_k,
            rerank_with=rerank_with,
            rerank_depth=rerank_depth,
            candidate_limit=candidate_limit,
            rrf_k=rrf_k,
            raw=raw,
            dense_options=dense_options,
            fuzzy=fuzzy,
            prefix=prefix,
            language=language,
        )
        run[query_id] = materialize_results(
            index.conn, index._decode_payload, ranked, top_k, include_documents=include_documents
        )
    return run


def _batch_rank_one(
    index,
    mode: str,
    query_id: str,
    query_text: str | None,
    query_vectors,
    *,
    top_k: int,
    rerank_with: str | None,
    rerank_depth: int,
    candidate_limit: int,
    rrf_k: int,
    raw: bool,
    dense_options: dict,
    fuzzy: bool | int = False,
    prefix: bool = False,
    language: str | None = None,
):
    if query_text is None:
        stage = " (lexical stage)" if mode == "hybrid" else ""
        raise ValueError(f"Query {query_id!r} has no stored query text for mode={mode!r}{stage}.")
    if mode == "lexical":
        base_limit = rerank_depth if rerank_with else top_k
        ranked = lexical_rank(
            index.conn,
            index._lexical,
            index._decode_payload,
            query_text,
            limit=base_limit,
            raw=raw,
            fuzzy=fuzzy,
            prefix=prefix,
            language=language,
            committed=index._committed_read,
        )
        if rerank_with:
            ranked = _rerank_vector_candidates(
                index, ranked, rerank_with, limit=top_k, query_text=query_text, query_id=query_id
            )
        return ranked
    lexical = lexical_rank(
        index.conn,
        index._lexical,
        index._decode_payload,
        query_text,
        limit=candidate_limit,
        raw=raw,
        fuzzy=fuzzy,
        prefix=prefix,
        language=language,
        committed=index._committed_read,
    )
    semantic = _semantic_rank(index, vectors=query_vectors, limit=candidate_limit, **dense_options)
    return reciprocal_rank_fusion(lexical, semantic, rrf_k)


def _semantic_batch(index, inputs, top_k: int, include_documents: bool, options: dict) -> Run:
    precision = options["precision"]
    rerank = options["rerank"]
    rerank_depth = options["rerank_depth"]
    nprobe = options.get("nprobe")
    if rerank == precision:
        raise ValueError(
            f"mode='semantic' is already {precision!r}-ranked; rerank={rerank!r} would "
            "be a no-op. Use a different precision, e.g. rerank='int16' for Binary >> "
            "Int16/Cosine."
        )
    if not index._committed_read:
        run = Run()
        for query_id, _, query_vectors in inputs:
            ranked = _semantic_rank(index, vectors=query_vectors, limit=top_k, **options)
            run[query_id] = materialize_results(
                index.conn,
                index._decode_payload,
                ranked,
                top_k,
                include_documents=include_documents,
            )
        return run
    return _matrix_batch(
        index, inputs, top_k, include_documents, precision, rerank, rerank_depth, nprobe
    )


def _load_batch_matrices(index, precision: str, rerank: str | None):
    dim = require_vector_dim(index.conn, precision)
    if dim is None:
        return None
    matrix = index._matrix(precision, dim)
    if not rerank:
        return dim, matrix, None, None
    rerank_dim = require_vector_dim(index.conn, rerank)
    if rerank_dim is None:
        return None
    return dim, matrix, rerank_dim, index._matrix(rerank, rerank_dim)


def _rerank_batch_hit(
    query_vectors: dict,
    first_stage_rowids,
    first_stage_scores,
    precision: str,
    rerank: str,
    rerank_dim: int,
    rerank_matrix,
    top_k: int,
):
    first_stage_field = SCORE_FIELD[precision]
    rerank_field = SCORE_FIELD[rerank]
    rerank_blob = resolve_query_blob(rerank, query_vectors, rerank_dim)
    first_stage_by_rowid = {
        rowid: score_value(precision, score)
        for rowid, score in zip(first_stage_rowids, first_stage_scores, strict=True)
    }
    rerank_rowids, rerank_scores = rerank_matrix.score_rowids(
        rerank_blob, first_stage_rowids, top_k
    )
    return [
        (
            rowid,
            {
                first_stage_field: first_stage_by_rowid[rowid],
                rerank_field: score_value(rerank, score),
            },
        )
        for rowid, score in zip(rerank_rowids, rerank_scores, strict=True)
    ]


def _collect_batch_hits(
    batch, stage1_results, precision: str, rerank: str | None, rerank_dim, rerank_matrix, top_k: int
):
    first_stage_field = SCORE_FIELD[precision]
    per_query = []
    needed_rowids = []
    for (query_id, _, query_vectors), (first_stage_rowids, first_stage_scores) in zip(
        batch, stage1_results, strict=True
    ):
        if rerank:
            hits = _rerank_batch_hit(
                query_vectors,
                first_stage_rowids,
                first_stage_scores,
                precision,
                rerank,
                rerank_dim,
                rerank_matrix,
                top_k,
            )
        else:
            hits = [
                (rowid, {first_stage_field: score_value(precision, score)})
                for rowid, score in zip(
                    first_stage_rowids[:top_k], first_stage_scores[:top_k], strict=True
                )
            ]
        per_query.append((query_id, hits))
        needed_rowids.extend(rowid for rowid, _ in hits)
    return per_query, needed_rowids


def _build_batch_results(
    decode_payload, hits, docs_by_rowid: dict, include_documents: bool
) -> list[SearchResult]:
    if include_documents:
        return [
            SearchResult(
                id=docs_by_rowid[rowid][0],
                document=decode_payload(docs_by_rowid[rowid][1]),
                **extra,
            )
            for rowid, extra in hits
            if rowid in docs_by_rowid
        ]
    return [
        SearchResult(id=docs_by_rowid[rowid], **extra)
        for rowid, extra in hits
        if rowid in docs_by_rowid
    ]


def _matrix_batch(
    index,
    inputs,
    top_k: int,
    include_documents: bool,
    precision: str,
    rerank: str | None,
    rerank_depth: int,
    nprobe: int | None = None,
) -> Run:
    if top_k < 0 or (rerank and rerank_depth < 0):
        raise ValueError("limit must be non-negative")
    run = Run()
    loaded = None
    budget = workspace(index.conn)
    first_stage_limit = rerank_depth if rerank else top_k
    input_iter = iter(inputs)
    while batch := list(islice(input_iter, 256)):
        if loaded is None:
            loaded = _load_batch_matrices(index, precision, rerank)
            if loaded is None:
                run.update((query_id, []) for query_id, _, _ in batch)
                continue
        dim, matrix, rerank_dim, rerank_matrix = loaded
        blobs = [resolve_query_blob(precision, query_vectors, dim) for _, _, query_vectors in batch]
        stage1_results = matrix.search(blobs, first_stage_limit, budget, nprobe=nprobe)
        per_query, needed_rowids = _collect_batch_hits(
            batch, stage1_results, precision, rerank, rerank_dim, rerank_matrix, top_k
        )
        docs_by_rowid = documents_for_rowids(index.conn, needed_rowids, include_documents)
        for query_id, hits in per_query:
            run[query_id] = _build_batch_results(
                index._decode_payload, hits, docs_by_rowid, include_documents
            )
    return run


def _semantic_rank(
    index,
    query_text: str | None = None,
    limit: int = 50,
    precision: str = "binary",
    rerank: str | None = None,
    rerank_depth: int = 200,
    vectors=None,
    nprobe: int | None = None,
):
    if rerank == precision:
        raise ValueError(
            f"mode='semantic' is already {precision!r}-ranked; rerank={rerank!r} would "
            "be a no-op. Use a different precision, e.g. rerank='int16' for Binary >> "
            "Int16/Cosine."
        )
    if vectors is None:
        required = {precision, rerank} if rerank else {precision}
        (vectors,) = resolve_query_vectors(index.conn, index._model, [(None, query_text)], required)
    if rerank and index._committed_read:
        return _semantic_rerank_committed(
            index, precision, rerank, vectors, rerank_depth, limit, nprobe=nprobe
        )
    first_stage_limit = rerank_depth if rerank else limit
    base_ranked = _vector_search(index, precision, vectors, first_stage_limit, nprobe=nprobe)
    if not rerank:
        return base_ranked
    return _rerank_vector_candidates(index, base_ranked, rerank, limit=limit, vectors=vectors)


def _semantic_rerank_committed(
    index,
    precision: str,
    rerank: str,
    vectors: dict,
    rerank_depth: int,
    limit: int,
    *,
    nprobe: int | None = None,
):
    if rerank_depth < 0 or limit < 0:
        raise ValueError("limit must be non-negative")
    dim = require_vector_dim(index.conn, precision)
    if dim is None:
        return []
    rerank_dim = require_vector_dim(index.conn, rerank)
    if rerank_dim is None:
        return []
    first_stage_blob = resolve_query_blob(precision, vectors, dim)
    rerank_blob = resolve_query_blob(rerank, vectors, rerank_dim)
    if not rerank_depth or not limit:
        return []
    ((first_stage_rowids, first_stage_scores),) = index._matrix(precision, dim).search(
        [first_stage_blob], rerank_depth, workspace(index.conn), nprobe=nprobe
    )
    if not first_stage_rowids:
        return []
    rerank_rowids, rerank_scores = index._matrix(rerank, rerank_dim).score_rowids(
        rerank_blob, first_stage_rowids, limit
    )
    first_stage_field = SCORE_FIELD[precision]
    rerank_field = SCORE_FIELD[rerank]
    first_stage_by_rowid = {
        rowid: score_value(precision, score)
        for rowid, score in zip(first_stage_rowids, first_stage_scores, strict=True)
    }
    doc_ids_by_rowid = documents_for_rowids(index.conn, rerank_rowids, include_documents=False)
    return [
        (
            doc_ids_by_rowid[rowid],
            {
                first_stage_field: first_stage_by_rowid[rowid],
                rerank_field: score_value(rerank, score),
            },
        )
        for rowid, score in zip(rerank_rowids, rerank_scores, strict=True)
        if rowid in doc_ids_by_rowid
    ]


def _rerank_vector_candidates(
    index,
    base_ranked,
    rerank_with: str,
    limit: int,
    vectors=None,
    query_text: str | None = None,
    query_id: str | None = None,
):
    """Second-stage vector rerank over an ordered ``(doc_id, extra)`` candidate list."""
    if not base_ranked:
        return []
    base_extra = dict(base_ranked)
    if vectors is None:
        (vectors,) = resolve_query_vectors(
            index.conn, index._model, [(query_id, query_text)], {rerank_with}
        )
    reranked = _vector_search(index, rerank_with, vectors, limit, list(base_extra))
    return [(doc_id, {**base_extra[doc_id], **extra}) for doc_id, extra in reranked]


def _vector_search(
    index,
    precision: str,
    vectors: dict,
    limit: int,
    candidate_ids: list[str] | None = None,
    *,
    nprobe: int | None = None,
):
    """Return the best matches at the requested precision, with their scores."""
    if limit < 0:
        raise ValueError("limit must be non-negative")
    dim = require_vector_dim(index.conn, precision)
    if dim is None:
        return []
    query_blob = resolve_query_blob(precision, vectors, dim)
    if limit == 0:
        return []
    score_field = SCORE_FIELD[precision]
    if index._committed_read:
        matrix = index._matrix(precision, dim)
        if candidate_ids is None:
            ((rowids, scores),) = matrix.search(
                [query_blob], limit, workspace(index.conn), nprobe=nprobe
            )
        else:
            candidate_rowids = list(rowids_for_ids(index.conn, "documents", candidate_ids).values())
            rowids, scores = matrix.score_rowids(query_blob, candidate_rowids, limit)
        doc_ids_by_rowid = documents_for_rowids(index.conn, rowids, include_documents=False)
        return [
            (doc_ids_by_rowid[rowid], {score_field: score_value(precision, score)})
            for rowid, score in zip(rowids, scores, strict=True)
            if rowid in doc_ids_by_rowid
        ]
    rows = stream_candidate_scores(
        index.conn, f"vec_documents_{precision}", precision, query_blob, candidate_ids, limit
    )
    return [(doc_id, {score_field: score_value(precision, score)}) for doc_id, score in rows]
