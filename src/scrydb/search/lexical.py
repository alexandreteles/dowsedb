"""Lexical Tantivy/BM25 ranking, snippets, highlighting, RRF fusion, and result materialization."""
from __future__ import annotations

import sqlite3

from ..models import SearchResult
from ..storage.lexical import as_or_query, quote_term, terms
from ..storage.sqlite import chunks

__all__ = [
    "as_or_query",
    "highlight",
    "lexical_rank",
    "materialize_results",
    "quote_term",
    "reciprocal_rank_fusion",
    "snippet",
    "terms",
]


def lexical_rank(
    conn: sqlite3.Connection,
    lexical_store,
    decode_payload,
    query: str,
    limit: int,
    raw: bool = False,
):
    return lexical_store.rank(conn, decode_payload, query, limit, raw=raw)


def snippet(
    conn: sqlite3.Connection,
    lexical_store,
    decode_payload,
    query: str,
    pre: str = "<b>",
    post: str = "</b>",
    ellipsis: str = "...",
    max_tokens: int = 30,
    limit: int = 20,
) -> "list[SearchResult]":
    """Short fragments of matching documents with match markup, via Tantivy's ``SnippetGenerator``."""
    return [
        SearchResult(id=doc_id, snippet=snippet_text, document=payload)
        for doc_id, payload, snippet_text in lexical_store.snippet_hits(
            conn,
            decode_payload,
            query,
            pre=pre,
            post=post,
            ellipsis=ellipsis,
            max_tokens=max_tokens,
            limit=limit,
        )
    ]


def highlight(
    conn: sqlite3.Connection,
    lexical_store,
    decode_payload,
    query: str,
    pre: str = "<b>",
    post: str = "</b>",
    limit: int = 20,
) -> "list[SearchResult]":
    """Full document text with match markup."""
    return [
        SearchResult(id=doc_id, highlight=highlighted_text, document=payload)
        for doc_id, payload, highlighted_text in lexical_store.highlight_hits(
            conn,
            decode_payload,
            query,
            pre=pre,
            post=post,
            limit=limit,
        )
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
            conn.execute(f"SELECT id, payload FROM documents WHERE id IN ({placeholders})", group).fetchall()
        )
    return [
        SearchResult(id=doc_id, document=decode_payload(payloads[doc_id]), **extra)
        for doc_id, extra in hits
        if doc_id in payloads
    ]
