"""Lexical FTS5/BM25 ranking, snippets, highlighting, RRF fusion, and result materialization."""
from __future__ import annotations

import re
import sqlite3
import warnings

from ..models import SearchResult
from ..storage.sqlite import chunks

# Allowlist, not a blocklist: keep only word characters as terms and
# discard everything else. Nothing outside \w ever reaches the FTS5 query string.
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def terms(text: str) -> "list[str]":
    return _WORD_RE.findall(text.lower())


def quote_term(term: str) -> str:
    """Turn *term* into an FTS5 double-quoted string literal."""
    return '"' + term.replace('"', '""') + '"'


def as_or_query(text: str) -> str:
    """Turn arbitrary free-form text into a safe FTS5 MATCH expression
    that OR-matches any of its words."""
    extracted = terms(text)
    if not extracted:
        return ""  # MATCH '' is itself a syntax error — caller must check
    return " OR ".join(quote_term(term) for term in extracted)


def resolve_bm25_text_weight(weight, legacy_b, legacy_k1, *, stacklevel: int = 4) -> float:
    if legacy_b is not None or legacy_k1 is not None:
        warnings.warn(
            "bm25_b and bm25_k1 are deprecated. FTS5 fixes b and k1. Use "
            "bm25_text_weight for the indexed text column.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
    if legacy_k1 is None:
        return 0.9 if weight is None else float(weight)
    if weight is not None:
        raise ValueError("Specify only one of bm25_text_weight and bm25_k1")
    return float(legacy_k1)


def lexical_rank(
    conn: sqlite3.Connection,
    query: str,
    limit: int,
    text_weight: float = 0.9,
    raw: bool = False,
):
    match_expr = query if raw else as_or_query(query)
    if not match_expr:
        return []
    cursor = conn.execute(
        """
        SELECT d.id, bm25(documents_fts, 0.0, ?) AS score
        FROM documents_fts JOIN documents d ON d.rowid = documents_fts.rowid
        WHERE documents_fts MATCH ?
        ORDER BY score, d.id LIMIT ?
        """,
        (text_weight, match_expr, limit),
    )
    # FTS5's bm25() is lower-is-better; negate so "higher is better"
    # holds for every ranker's score, matching cosine/rrf.
    return [(doc_id, {"score": -score}) for doc_id, score in cursor.fetchall()]


def snippet(
    conn: sqlite3.Connection,
    decode_payload,
    query: str,
    column: int = -1,
    pre: str = "<b>",
    post: str = "</b>",
    ellipsis: str = "...",
    max_tokens: int = 30,
    limit: int = 20,
) -> "list[SearchResult]":
    """Short fragments of matching documents with match markup, via SQLite's ``snippet()``."""
    bounded_tokens = max(1, min(int(max_tokens), 64))
    match_expr = as_or_query(query)
    if not match_expr:
        return []
    cursor = conn.execute(
        """
        SELECT d.id, d.payload, snippet(documents_fts, ?, ?, ?, ?, ?) AS snippet_text
        FROM documents_fts JOIN documents d ON d.rowid = documents_fts.rowid
        WHERE documents_fts MATCH ? LIMIT ?
        """,
        (column, pre, post, ellipsis, bounded_tokens, match_expr, limit),
    )
    return [
        SearchResult(id=doc_id, snippet=snippet_text, document=decode_payload(payload))
        for doc_id, payload, snippet_text in cursor.fetchall()
    ]


def highlight(
    conn: sqlite3.Connection,
    decode_payload,
    query: str,
    column: int = 1,
    pre: str = "<b>",
    post: str = "</b>",
    limit: int = 20,
) -> "list[SearchResult]":
    """Full text with match markup. FTS column 1 contains the document text; column 0 its unindexed ID."""
    match_expr = as_or_query(query)
    if not match_expr:
        return []
    cursor = conn.execute(
        """
        SELECT d.id, d.payload, highlight(documents_fts, ?, ?, ?) AS highlighted_text
        FROM documents_fts JOIN documents d ON d.rowid = documents_fts.rowid
        WHERE documents_fts MATCH ? LIMIT ?
        """,
        (column, pre, post, match_expr, limit),
    )
    return [
        SearchResult(id=doc_id, highlight=highlighted_text, document=decode_payload(payload))
        for doc_id, payload, highlighted_text in cursor.fetchall()
    ]


def reciprocal_rank_fusion(lexical, semantic, rrf_k: int):
    lexical_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(lexical, start=1)}
    semantic_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(semantic, start=1)}
    lexical_extra = dict(lexical)
    semantic_extra = dict(semantic)

    scores: dict[str, float] = {}
    for ranks in (lexical_ranks, semantic_ranks):
        for doc_id, rank in ranks.items():
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

    # Break ties at the cutoff by external document ID.
    ranked_ids = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
    return [
        (
            doc_id,
            {
                "rrf_score": scores[doc_id],
                "lexical_rank": lexical_ranks.get(doc_id),
                "semantic_rank": semantic_ranks.get(doc_id),
                **lexical_extra.get(doc_id, {}),
                **semantic_extra.get(doc_id, {}),
            },
        )
        for doc_id in ranked_ids
    ]


def materialize_results(
    conn: sqlite3.Connection,
    decode_payload,
    ranked,
    limit: int,
    *,
    include_documents: bool = True,
) -> "list[SearchResult]":
    hits = ranked[:limit]
    if not include_documents:
        return [SearchResult(id=doc_id, **extra) for doc_id, extra in hits]
    doc_ids = [doc_id for doc_id, _ in hits]
    payloads = {}
    for group in chunks(doc_ids):
        placeholders = ",".join("?" for _ in group)
        payloads.update(
            conn.execute(f"SELECT id, payload FROM documents WHERE id IN ({placeholders})", group)
        )
    return [
        SearchResult(id=doc_id, document=decode_payload(payloads[doc_id]), **extra)
        for doc_id, extra in hits
        if doc_id in payloads
    ]
