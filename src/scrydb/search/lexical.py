"""Lexical Tantivy/BM25 ranking, snippets, highlighting, RRF fusion, and result materialization."""
from __future__ import annotations

import re
import sqlite3

from ..models import SearchResult
from ..storage.sqlite import chunks

# Allowlist, not a blocklist: keep only word characters so arbitrary user
# text never triggers query parser syntax errors.
_WORD_RE = re.compile(r"\w+", re.UNICODE)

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


def terms(text: str) -> "list[str]":
    return _WORD_RE.findall(text.lower())


def quote_term(term: str) -> str:
    """Turn *term* into a Tantivy double-quoted string literal."""
    return '"' + term.replace('"', '""') + '"'


def as_or_query(text: str) -> str:
    """Turn arbitrary free-form text into a safe Tantivy OR query expression."""
    extracted = terms(text)
    if not extracted:
        return ""
    return " OR ".join(quote_term(term) for term in extracted)


def _parse_query(index, query: str, *, raw: bool):
    expr = query.strip() if raw else as_or_query(query)
    if not expr:
        return None
    return index.parse_query(expr, ["text"])


def _prepare_markup(conn: sqlite3.Connection, lexical_store, decode_payload, query: str, limit: int):
    if limit <= 0:
        return None
    index = lexical_store.ensure_synced(conn, decode_payload)
    parsed = _parse_query(index, query, raw=False)
    if parsed is None:
        return None
    searcher = index.searcher()
    if searcher.num_docs == 0:
        return None
    hits = searcher.search(parsed, limit).hits
    if not hits:
        return None
    doc_ids = [searcher.doc(addr).get_first("id") for _, addr in hits]
    return searcher, parsed, lexical_store.schema, doc_ids


def _render_spans(raw_bytes: bytes, spans: "list[tuple[int, int]]", pre: str, post: str) -> str:
    if not spans:
        return raw_bytes.decode("utf-8")
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if start < cursor or end > len(raw_bytes):
            continue
        parts.append(raw_bytes[cursor:start].decode("utf-8"))
        parts.append(pre)
        parts.append(raw_bytes[start:end].decode("utf-8"))
        parts.append(post)
        cursor = end
    parts.append(raw_bytes[cursor:].decode("utf-8"))
    return "".join(parts)


def lexical_rank(
    conn: sqlite3.Connection,
    lexical_store,
    decode_payload,
    query: str,
    limit: int,
    raw: bool = False,
):
    if limit <= 0:
        return []
    index = lexical_store.ensure_synced(conn, decode_payload)
    parsed = _parse_query(index, query, raw=raw)
    if parsed is None:
        return []
    searcher = index.searcher()
    if searcher.num_docs == 0:
        return []
    hits = searcher.search(parsed, limit).hits
    ranked = [(searcher.doc(addr).get_first("id"), float(score)) for score, addr in hits]
    # Deterministic tie-breaking by ascending external ID on equal BM25 scores.
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return [(doc_id, {"score": score}) for doc_id, score in ranked]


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
    import tantivy

    from ..storage import sqlite as sqlite_store

    prepared = _prepare_markup(conn, lexical_store, decode_payload, query, limit)
    if prepared is None:
        return []
    searcher, parsed, schema, doc_ids = prepared
    docs = sqlite_store.document_texts_for_ids(conn, doc_ids, decode_payload)
    generator = tantivy.SnippetGenerator.create(searcher, parsed, schema, "text")
    generator.set_max_num_chars(max(1, min(int(max_tokens), 64)) * 6)

    results = []
    for doc_id in doc_ids:
        if doc_id not in docs:
            continue
        payload, text = docs[doc_id]
        snip = generator.snippet_from_doc(tantivy.Document(text=text))
        rendered = _render_spans(
            snip.fragment().encode("utf-8"),
            [(span.start, span.end) for span in snip.highlighted()],
            pre,
            post,
        )
        frag_range = snip.fragment_range()
        if frag_range.start > 0:
            rendered = ellipsis + rendered
        if frag_range.end < len(text.encode("utf-8")):
            rendered = rendered + ellipsis
        results.append(SearchResult(id=doc_id, snippet=rendered, document=payload))
    return results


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
    import tantivy

    from ..storage import sqlite as sqlite_store

    prepared = _prepare_markup(conn, lexical_store, decode_payload, query, limit)
    if prepared is None:
        return []
    searcher, parsed, schema, doc_ids = prepared
    docs = sqlite_store.document_texts_for_ids(conn, doc_ids, decode_payload)
    generator = tantivy.SnippetGenerator.create(searcher, parsed, schema, "text")

    results = []
    for doc_id in doc_ids:
        if doc_id not in docs:
            continue
        payload, text = docs[doc_id]
        raw_bytes = text.encode("utf-8")
        generator.set_max_num_chars(max(16, len(raw_bytes) + 64))
        snip = generator.snippet_from_doc(tantivy.Document(text=text))
        base = snip.fragment_range().start
        spans = [(base + span.start, base + span.end) for span in snip.highlighted()]
        results.append(SearchResult(id=doc_id, highlight=_render_spans(raw_bytes, spans, pre, post), document=payload))
    return results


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
