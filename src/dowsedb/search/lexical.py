"""Lexical Tantivy/BM25 ranking, snippets, highlighting, RRF fusion, and result materialization.

This module turns user queries into safe Tantivy queries across multilingual
scripts, runs BM25 ranking, generates UTF-8 byte-offset snippets and
highlights, combines ranked lists with Reciprocal Rank Fusion (RRF), and
hydrates `SearchResult` objects from SQLite.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any

from ..models import SearchResult
from ..storage import analyzers
from ..storage.sqlite import chunks

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Callable, Sequence

# Allowlist, not a blocklist: keep only word characters so arbitrary user
# text never triggers query parser syntax errors.
_WORD_RE = re.compile(r"\w+", re.UNICODE)

__all__ = [
    "as_or_query",
    "highlight",
    "lexical_rank",
    "materialize_results",
    "normalize_fuzzy",
    "quote_term",
    "reciprocal_rank_fusion",
    "snippet",
    "terms",
]


def normalize_fuzzy(fuzzy: bool | int) -> int:
    """Validate `fuzzy` into a Tantivy Levenshtein edit distance in `0..2`.

    Args:
        fuzzy (bool | int): `False`/`0` for exact terms, `True`/`1` for edit
            distance 1, or `2` for edit distance 2.

    Returns:
        int: Normalized edit distance (`0`, `1`, or `2`).

    Raises:
        ValueError: If `fuzzy` is not a `bool` or an `int` in `0..2`.
    """
    if isinstance(fuzzy, bool):
        return 1 if fuzzy else 0
    if isinstance(fuzzy, int) and 0 <= fuzzy <= 2:
        return fuzzy
    raise ValueError("fuzzy must be False, True, or an integer in 0..2")


def terms(text: str) -> list[str]:
    """Extract normalized search tokens from `text` across multilingual scripts.

    Args:
        text (str): Input query or text string.

    Returns:
        list[str]: Lowercased word tokens, spaceless script runs, and Indic
            word tokens in extraction order.
    """
    word_terms, spaceless_runs, indic_words = analyzers.split_query_segments(text)
    extracted = [term.replace("İ", "i").lower() for term in word_terms]
    extracted.extend(spaceless_runs)
    extracted.extend(indic_words)
    return extracted


def quote_term(term: str) -> str:
    """Turn `term` into a Tantivy double-quoted string literal.

    Args:
        term (str): Raw token text.

    Returns:
        str: Escaped and double-quoted Tantivy query term.
    """
    return '"' + term.replace("\\", "\\\\").replace('"', '\\"') + '"'


def as_or_query(text: str) -> str:
    """Turn free-form text into a safe Tantivy `OR` query expression.

    Args:
        text (str): Arbitrary user query text.

    Returns:
        str: Space-separated `OR` expression of quoted terms, or `""` when no
            searchable tokens exist.
    """
    extracted = terms(text)
    if not extracted:
        return ""
    return " OR ".join(quote_term(term) for term in extracted)


def _cjk_run_clause(run: str) -> str:
    """Expand a spaceless script run into overlapping bigram phrases (or a single-char term)."""
    if len(run) <= 1:
        return quote_term(run)
    clauses = [quote_term(run[i : i + 2]) for i in range(len(run) - 1)]
    if 2 < len(run) <= 8:
        clauses.insert(0, f"{quote_term(run)}^2")
    return " OR ".join(clauses)


def _build_fuzzy_fields(word_fields: list[str], fuzzy_distance: int, prefix: bool):
    if fuzzy_distance == 0 and not prefix:
        return None
    # Apply fuzzy/prefix only to word fields — never to single-char CJK tokens.
    return dict.fromkeys(word_fields, (prefix, fuzzy_distance, True))


def _parse_query(
    index,
    lexical_store,
    query: str,
    *,
    raw: bool,
    fuzzy: bool | int = False,
    prefix: bool = False,
    language: str | None = None,
):
    fuzzy_distance = normalize_fuzzy(fuzzy)
    if not isinstance(prefix, bool):
        raise ValueError("prefix must be a bool")  # noqa: TRY004 - preserve public ValueError API

    config = lexical_store.config
    word_fields = config.word_fields(language)
    fuzzy_fields = _build_fuzzy_fields(word_fields, fuzzy_distance, prefix)
    boosts = config.field_boosts(word_fields)

    if raw:
        expr = query.strip()
        if not expr:
            return None
        if config.mode != "custom":
            expr = analyzers.fold_text(expr)
        return index.parse_query(expr, word_fields, field_boosts=boosts, fuzzy_fields=fuzzy_fields)

    if config.is_callable_custom:
        pts = analyzers.pre_tokenize(query, lexical_store.custom_tokenizer)
        unique_tokens = list(dict.fromkeys(tok.text for tok in pts.tokens if tok.text))
        if not unique_tokens:
            return None
        expr = " OR ".join(quote_term(tok) for tok in unique_tokens)
        return index.parse_query(expr, ["text"], fuzzy_fields=fuzzy_fields)

    if config.mode == "custom":
        # Preserve punctuation/symbols inside quoted whitespace tokens so custom TextAnalyzers decide splits.
        parts = [part for part in query.split() if part]
        if not parts:
            return None
        expr = " OR ".join(quote_term(part) for part in parts)
        return index.parse_query(expr, ["text"], fuzzy_fields=fuzzy_fields)

    word_terms, spaceless_runs, indic_words = analyzers.split_query_segments(query)
    if not word_terms and not spaceless_runs and not indic_words:
        return None

    if not spaceless_runs and not indic_words:
        expr = " OR ".join(quote_term(term) for term in word_terms)
        return index.parse_query(expr, word_fields, field_boosts=boosts, fuzzy_fields=fuzzy_fields)

    clauses: list[str] = []
    if word_terms:
        word_expr = " OR ".join(quote_term(term) for term in word_terms)
        for field in word_fields:
            boost = "^2" if field == "text" and len(word_fields) > 1 else ""
            clauses.append(f"{field}:({word_expr}){boost}")

    special_parts = [_cjk_run_clause(run) for run in spaceless_runs]
    special_parts.extend(quote_term(word) for word in indic_words)
    if special_parts:
        clauses.append(f"text_cjk:({' OR '.join(special_parts)})")

    # Also query Tamil-stemmed field when Tamil stemming is active on Indic query terms.
    if indic_words and (config.language == "tamil" or "tamil" in config.languages):
        tamil_field = "text" if config.language == "tamil" else "text_tamil"
        if tamil_field in word_fields:
            tamil_expr = " OR ".join(quote_term(word) for word in indic_words)
            clauses.append(f"{tamil_field}:({tamil_expr})")

    return index.parse_query(" OR ".join(clauses), word_fields, fuzzy_fields=fuzzy_fields)


def _prepare_markup(
    conn: sqlite3.Connection,
    lexical_store,
    decode_payload,
    query: str,
    limit: int,
    *,
    language: str | None = None,
    committed: bool = True,
):
    if limit <= 0:
        return None
    index = lexical_store.ensure_synced(conn, decode_payload, committed=committed)
    parsed = _parse_query(index, lexical_store, query, raw=False, language=language)
    if parsed is None:
        return None
    searcher = index.searcher()
    if searcher.num_docs == 0:
        return None
    hits = searcher.search(parsed, limit).hits
    if not hits:
        return None
    ranked = [(searcher.doc(addr).get_first("id"), float(score)) for score, addr in hits]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    doc_ids = [doc_id for doc_id, _ in ranked]
    return searcher, parsed, lexical_store.schema, doc_ids


def _display_source_bytes(text: str, folded: str) -> tuple[bytes, bytes]:
    display_bytes = text.encode("utf-8")
    folded_bytes = folded.encode("utf-8")
    # Preserve original accents (e.g. Greek tonos, Russian ё) only when NFC holds and
    # UTF-8 byte lengths match, which guarantees identical per-character byte offsets.
    if len(display_bytes) == len(folded_bytes) and (
        text == folded or unicodedata.is_normalized("NFC", text)
    ):
        return display_bytes, folded_bytes
    return folded_bytes, folded_bytes


def _merge_spans(spans: list[tuple[int, int]], max_len: int) -> list[tuple[int, int]]:
    valid = sorted((s, e) for s, e in spans if 0 <= s < e <= max_len)
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _render_spans(raw_bytes: bytes, spans: list[tuple[int, int]], pre: str, post: str) -> str:
    merged = _merge_spans(spans, len(raw_bytes))
    if not merged:
        return raw_bytes.decode("utf-8")
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        parts.append(raw_bytes[cursor:start].decode("utf-8"))
        parts.append(pre)
        parts.append(raw_bytes[start:end].decode("utf-8"))
        parts.append(post)
        cursor = end
    parts.append(raw_bytes[cursor:].decode("utf-8"))
    return "".join(parts)


def _doc_markup_fields(
    config: analyzers.LexicalConfig, folded: str, doc_lang: str | None
) -> list[str]:
    fields = ["text"]
    if config.languages and doc_lang is not None:
        resolved = analyzers.resolve_doc_language(doc_lang)
        if resolved in config.languages:
            fields.append(f"text_{resolved}")
    if config.uses_special_script_field and analyzers.has_special_script(folded):
        fields.append("text_cjk")
    return fields


def _callable_match_spans(text: str, query_tokens: set[str], custom_fn) -> list[tuple[int, int]]:
    pts = analyzers.pre_tokenize(text, custom_fn)
    return [
        (tok.char_offset_from, tok.char_offset_to)
        for tok in pts.tokens
        if tok.text in query_tokens and tok.char_offset_from < tok.char_offset_to
    ]


def _slice_utf8_window(
    text: str, spans: list[tuple[int, int]], max_chars: int, pre: str, post: str, ellipsis: str
) -> str:
    """Render a snippet window around the first matched byte span for custom pre-tokenized fields."""
    raw_bytes = text.encode("utf-8")
    merged = _merge_spans(spans, len(raw_bytes))
    if not merged:
        trimmed = text[:max_chars]
        return trimmed + (ellipsis if len(trimmed) < len(text) else "")
    first_start, first_end = merged[0]
    match_char_start = len(raw_bytes[:first_start].decode("utf-8"))
    match_char_end = len(raw_bytes[:first_end].decode("utf-8"))
    pad = max(0, (max_chars - (match_char_end - match_char_start)) // 2)
    win_char_start = max(0, match_char_start - pad)
    win_char_end = min(
        len(text), win_char_start + max(max_chars, match_char_end - match_char_start)
    )
    win_byte_start = len(text[:win_char_start].encode("utf-8"))
    win_byte_end = len(text[:win_char_end].encode("utf-8"))
    local_spans = [
        (max(s, win_byte_start) - win_byte_start, min(e, win_byte_end) - win_byte_start)
        for s, e in merged
        if e > win_byte_start and s < win_byte_end
    ]
    rendered = _render_spans(raw_bytes[win_byte_start:win_byte_end], local_spans, pre, post)
    if win_char_start > 0:
        rendered = ellipsis + rendered
    if win_char_end < len(text):
        rendered = rendered + ellipsis
    return rendered


def lexical_rank(
    conn: sqlite3.Connection,
    lexical_store: Any,
    decode_payload: Callable[[Any], Any],
    query: str,
    limit: int,
    raw: bool = False,
    *,
    fuzzy: bool | int = False,
    prefix: bool = False,
    language: str | None = None,
    committed: bool = True,
) -> list[tuple[str, dict[str, float]]]:
    """Rank matching documents with Tantivy BM25.

    Orders hits by descending BM25 score and breaks ties by ascending external
    document ID.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        lexical_store (Any): `TantivyStore` managing the full-text index.
        decode_payload (Callable[[Any], Any]): JSON decoder for stored payloads.
        query (str): Query text or raw Tantivy query syntax when `raw=True`.
        limit (int): Maximum number of hits to return. Values `<= 0` return an
            empty list after option validation.
        raw (bool): Interpret `query` directly with Tantivy's query parser.
        fuzzy (bool | int): Levenshtein edit distance (`False`/`0`, `True`/`1`,
            or `2`).
        prefix (bool): Enable prefix matching on word fields.
        language (str | None): Optional query language hint when per-document
            stemming is configured.
        committed (bool): When `False`, read from an ephemeral in-memory
            snapshot so uncommitted SQLite changes are visible.

    Returns:
        list[tuple[str, dict[str, float]]]: Ranked `(doc_id, {"score": bm25})`
            tuples.

    Raises:
        ValueError: If `fuzzy`, `prefix`, `language`, or raw Tantivy syntax is
            invalid.
    """
    # Validate options even when limit <= 0 so invalid values fail consistently.
    normalize_fuzzy(fuzzy)
    if not isinstance(prefix, bool):
        raise ValueError("prefix must be a bool")  # noqa: TRY004 - preserve public ValueError API
    if limit <= 0:
        return []
    index = lexical_store.ensure_synced(conn, decode_payload, committed=committed)
    parsed = _parse_query(
        index, lexical_store, query, raw=raw, fuzzy=fuzzy, prefix=prefix, language=language
    )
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
    lexical_store: Any,
    decode_payload: Callable[[Any], Any],
    query: str,
    pre: str = "<b>",
    post: str = "</b>",
    ellipsis: str = "...",
    max_tokens: int = 30,
    limit: int = 20,
    *,
    language: str | None = None,
    committed: bool = True,
) -> list[SearchResult]:
    """Return short fragments of matching documents with match markup.

    Uses Tantivy's `SnippetGenerator` (or UTF-8 byte windows for callable
    custom tokenizers) and preserves UTF-8 byte offsets.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        lexical_store (Any): `TantivyStore` managing the full-text index.
        decode_payload (Callable[[Any], Any]): JSON decoder for stored payloads.
        query (str): Lexical query text.
        pre (str): Markup prefix inserted before each matched span.
        post (str): Markup suffix inserted after each matched span.
        ellipsis (str): Marker added when a fragment is trimmed.
        max_tokens (int): Approximate token budget per snippet (`1..64`).
        limit (int): Maximum number of matching documents to return.
        language (str | None): Optional query language hint.
        committed (bool): When `False`, read from an uncommitted snapshot.

    Returns:
        list[SearchResult]: Ranked hits with `id`, `snippet`, and `document`
            fields.

    Raises:
        ValueError: If `language` is not a supported stemmer language.
    """
    import tantivy

    from ..storage import sqlite as sqlite_store

    prepared = _prepare_markup(
        conn, lexical_store, decode_payload, query, limit, language=language, committed=committed
    )
    if prepared is None:
        return []
    searcher, parsed, schema, doc_ids = prepared
    docs = sqlite_store.document_texts_for_ids(conn, doc_ids, decode_payload)
    config = lexical_store.config
    max_chars = max(1, min(int(max_tokens), 64)) * 6

    if config.is_callable_custom:
        q_tokens = {
            tok.text
            for tok in analyzers.pre_tokenize(query, lexical_store.custom_tokenizer).tokens
            if tok.text
        }
        return [
            SearchResult(
                id=doc_id,
                snippet=_slice_utf8_window(
                    docs[doc_id][1],
                    _callable_match_spans(
                        docs[doc_id][1], q_tokens, lexical_store.custom_tokenizer
                    ),
                    max_chars,
                    pre,
                    post,
                    ellipsis,
                ),
                document=docs[doc_id][0],
            )
            for doc_id in doc_ids
            if doc_id in docs
        ]

    generators: dict[str, tantivy.SnippetGenerator] = {}
    results = []
    for doc_id in doc_ids:
        if doc_id not in docs:
            continue
        payload, text, doc_lang = docs[doc_id]
        folded = text if config.mode == "custom" else analyzers.fold_text(text)
        source_bytes, _ = _display_source_bytes(text, folded)

        best_snip = None
        best_count = -1
        for field in _doc_markup_fields(config, folded, doc_lang):
            gen = generators.get(field)
            if gen is None:
                gen = tantivy.SnippetGenerator.create(searcher, parsed, schema, field)
                gen.set_max_num_chars(max_chars)
                generators[field] = gen
            cand = gen.snippet_from_doc(tantivy.Document(**{field: folded}))
            count = len(cand.highlighted())
            if count > best_count:
                best_count = count
                best_snip = cand
        assert best_snip is not None
        frag_range = best_snip.fragment_range()
        frag_bytes = source_bytes[frag_range.start : frag_range.end]
        rendered = _render_spans(
            frag_bytes,
            [(span.start, span.end) for span in best_snip.highlighted()],
            pre,
            post,
        )
        if frag_range.start > 0:
            rendered = ellipsis + rendered
        if frag_range.end < len(source_bytes):
            rendered = rendered + ellipsis
        results.append(SearchResult(id=doc_id, snippet=rendered, document=payload))
    return results


def highlight(
    conn: sqlite3.Connection,
    lexical_store: Any,
    decode_payload: Callable[[Any], Any],
    query: str,
    pre: str = "<b>",
    post: str = "</b>",
    limit: int = 20,
    *,
    language: str | None = None,
    committed: bool = True,
) -> list[SearchResult]:
    """Return full document text with lexical match markup.

    Preserves UTF-8 byte offsets across all matched spans.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        lexical_store (Any): `TantivyStore` managing the full-text index.
        decode_payload (Callable[[Any], Any]): JSON decoder for stored payloads.
        query (str): Lexical query text.
        pre (str): Markup prefix inserted before each matched span.
        post (str): Markup suffix inserted after each matched span.
        limit (int): Maximum number of matching documents to return.
        language (str | None): Optional query language hint.
        committed (bool): When `False`, read from an uncommitted snapshot.

    Returns:
        list[SearchResult]: Ranked hits with `id`, `highlight`, and `document`
            fields.

    Raises:
        ValueError: If `language` is not a supported stemmer language.
    """
    import tantivy

    from ..storage import sqlite as sqlite_store

    prepared = _prepare_markup(
        conn, lexical_store, decode_payload, query, limit, language=language, committed=committed
    )
    if prepared is None:
        return []
    searcher, parsed, schema, doc_ids = prepared
    docs = sqlite_store.document_texts_for_ids(conn, doc_ids, decode_payload)
    config = lexical_store.config

    if config.is_callable_custom:
        q_tokens = {
            tok.text
            for tok in analyzers.pre_tokenize(query, lexical_store.custom_tokenizer).tokens
            if tok.text
        }
        return [
            SearchResult(
                id=doc_id,
                highlight=_render_spans(
                    docs[doc_id][1].encode("utf-8"),
                    _callable_match_spans(
                        docs[doc_id][1], q_tokens, lexical_store.custom_tokenizer
                    ),
                    pre,
                    post,
                ),
                document=docs[doc_id][0],
            )
            for doc_id in doc_ids
            if doc_id in docs
        ]

    generators: dict[str, tantivy.SnippetGenerator] = {}
    results = []
    for doc_id in doc_ids:
        if doc_id not in docs:
            continue
        payload, text, doc_lang = docs[doc_id]
        folded = text if config.mode == "custom" else analyzers.fold_text(text)
        source_bytes, folded_bytes = _display_source_bytes(text, folded)
        all_spans: list[tuple[int, int]] = []
        for field in _doc_markup_fields(config, folded, doc_lang):
            gen = generators.get(field)
            if gen is None:
                gen = tantivy.SnippetGenerator.create(searcher, parsed, schema, field)
                generators[field] = gen
            gen.set_max_num_chars(max(16, len(folded_bytes) + 64))
            snip = gen.snippet_from_doc(tantivy.Document(**{field: folded}))
            base = snip.fragment_range().start
            all_spans.extend((base + span.start, base + span.end) for span in snip.highlighted())
        results.append(
            SearchResult(
                id=doc_id,
                highlight=_render_spans(source_bytes, all_spans, pre, post),
                document=payload,
            )
        )
    return results


def reciprocal_rank_fusion(
    lexical: Sequence[tuple[str, dict[str, Any]]],
    semantic: Sequence[tuple[str, dict[str, Any]]],
    rrf_k: int,
) -> list[tuple[str, dict[str, Any]]]:
    """Combine lexical and semantic ranked lists with Reciprocal Rank Fusion.

    Computes `sum(1.0 / (rrf_k + rank))` for each document ID, sorts by
    descending `rrf_score`, breaks ties by ascending document ID, and keeps
    stage score and rank fields.

    Args:
        lexical (Sequence[tuple[str, dict[str, Any]]]): Ordered lexical
            `(doc_id, fields)` pairs.
        semantic (Sequence[tuple[str, dict[str, Any]]]): Ordered semantic
            `(doc_id, fields)` pairs.
        rrf_k (int): Positive RRF smoothing constant.

    Returns:
        list[tuple[str, dict[str, Any]]]: Fused `(doc_id, fields)` pairs
            containing `rrf_score`, `lexical_rank`, `semantic_rank`, and all
            preserved stage fields.

    Raises:
        ValueError: If `rrf_k < 1`.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be positive")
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
    decode_payload: Callable[[Any], Any],
    ranked: Sequence[tuple[str, dict[str, Any]]],
    limit: int,
    *,
    include_documents: bool = True,
) -> list[SearchResult]:
    """Convert ranked `(doc_id, fields)` tuples into `SearchResult` objects.

    Args:
        conn (sqlite3.Connection): Active SQLite or `libsql` connection.
        decode_payload (Callable[[Any], Any]): JSON decoder for stored payloads.
        ranked (Sequence[tuple[str, dict[str, Any]]]): Ranked `(doc_id, fields)`
            entries.
        limit (int): Non-negative maximum number of hits to keep.
        include_documents (bool): Fetch and decode `documents.payload` when
            `True`.

    Returns:
        list[SearchResult]: Materialized search hits in ranked order.

    Raises:
        ValueError: If `limit < 0`.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")
    hits = ranked[:limit]
    if not include_documents:
        return [SearchResult(id=doc_id, **extra) for doc_id, extra in hits]
    doc_ids = [doc_id for doc_id, _ in hits]
    payloads = {}
    for group in chunks(doc_ids):
        placeholders = ",".join("?" for _ in group)
        payloads.update(
            conn.execute(
                f"SELECT id, payload FROM documents WHERE id IN ({placeholders})", group
            ).fetchall()
        )
    return [
        SearchResult(id=doc_id, document=decode_payload(payloads[doc_id]), **extra)
        for doc_id, extra in hits
        if doc_id in payloads
    ]
