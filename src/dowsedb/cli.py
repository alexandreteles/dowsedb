"""Command-line interface for `dowsedb`.

This module wraps `dowsedb.core.Index` and `dowsedb.models.Run` with
`argparse` so you can index, compact, and search databases from the shell or
Docker without writing Python.

Every flag has a matching `DOWSEDB_*` environment variable. Explicit CLI flags
take priority over environment variables.

## Subcommands

- `dowsedb index`: Index document and/or query JSONL files into a database.
- `dowsedb optimize`: Compact Tantivy full-text segments and memory-mapped
  vector/IVF sidecars.
- `dowsedb search <query>`: Run one ad-hoc query and print JSON results to
  standard output.
- `dowsedb batch-search`: Run all stored queries and write a 6-column TREC run
  file.
- `dowsedb auto`: Environment-driven pipeline used as the default Docker
  command in `/data`. It indexes any present input files, then runs either an
  ad-hoc `--query` or a batch search over stored queries.

## Environment variables

- Database and indexing: `DOWSEDB_DB`, `DOWSEDB_CACHE_DIR`, `DOWSEDB_BACKEND`,
  `DOWSEDB_SYNC_URL`, `DOWSEDB_AUTH_TOKEN`, `DOWSEDB_WAL`,
  `DOWSEDB_WARM_WRITER`, `DOWSEDB_LEXICAL_THREADS`, `DOWSEDB_LANGUAGE`,
  `DOWSEDB_LANGUAGES`, `DOWSEDB_MODEL`, `DOWSEDB_ID_FIELD`,
  `DOWSEDB_DOC_ID_FIELD`, `DOWSEDB_QUERY_ID_FIELD`, `DOWSEDB_TEXT_FIELD`,
  `DOWSEDB_LANG_FIELD`, `DOWSEDB_EMBEDDING_FIELD`, `DOWSEDB_STORE_INT16`,
  `DOWSEDB_STORE_FULL`, `DOWSEDB_STORE_INT8`, `DOWSEDB_STORE_INT4`,
  `DOWSEDB_DOCUMENTS`, `DOWSEDB_QUERIES`.
- Search and output: `DOWSEDB_MODE`, `DOWSEDB_PRECISION`, `DOWSEDB_RERANK`,
  `DOWSEDB_TOP_K`, `DOWSEDB_RERANK_DEPTH`, `DOWSEDB_CANDIDATE_LIMIT`,
  `DOWSEDB_RRF_K`, `DOWSEDB_NPROBE`, `DOWSEDB_FUZZY`, `DOWSEDB_PREFIX`,
  `DOWSEDB_QUERY_LANGUAGE`, `DOWSEDB_SCORES_ONLY`, `DOWSEDB_QUERY`,
  `DOWSEDB_OUTPUT`, `DOWSEDB_TAG`.

## Usage

```bash
dowsedb index --documents corpus.jsonl --queries queries.jsonl --db idx.db
dowsedb search "some query" --db idx.db --mode hybrid --rerank int16
dowsedb batch-search --db idx.db --mode hybrid --output run.trec
dowsedb optimize --db idx.db
```
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .core import Index, SearchResult, SentenceEmbedding


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value or default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _fuzzy_type(value: str) -> int:
    normalized = value.strip().lower()
    if normalized in ("false", "no", "off", "0", ""):
        return 0
    if normalized in ("true", "yes", "on", "1"):
        return 1
    if normalized == "2":
        return 2
    raise argparse.ArgumentTypeError(f"invalid fuzzy {value!r}; expected false, true, 0, 1, or 2")


def _rerank_type(value: str):
    normalized = value.lower()
    if normalized in ("none", "false", ""):
        return False
    if normalized in ("binary", "int4", "int8", "int16", "float"):
        return normalized
    if normalized == "true":
        return True
    raise argparse.ArgumentTypeError(
        f"invalid rerank {value!r}; expected none, binary, int4, int8, int16, or float"
    )


def _result_to_dict(result: SearchResult) -> dict:
    return dict(result)


def _print_results(results) -> None:
    print(
        json.dumps([_result_to_dict(r) for r in results], ensure_ascii=False, indent=2, default=str)
    )


def _open_index(args: argparse.Namespace, *, attach_model: bool = True) -> Index:
    connect_kwargs: dict[str, str] = {}
    if args.sync_url:
        if args.backend != "libsql":
            raise SystemExit("dowsedb: --sync-url requires --backend libsql")
        connect_kwargs["sync_url"] = args.sync_url
    if args.auth_token is not None:
        if args.backend != "libsql":
            raise SystemExit("dowsedb: --auth-token requires --backend libsql")
        connect_kwargs["auth_token"] = args.auth_token
    index = Index.open(
        args.db,
        backend=args.backend,
        cache_dir=args.cache_dir,
        wal=args.wal,
        warm_writer=args.warm_writer,
        lexical_threads=args.lexical_threads,
        language=args.language,
        languages=args.languages,
        **connect_kwargs,
    )
    try:
        if args.sync_url:
            index.sync()
        if attach_model and getattr(args, "model", None):
            index.add_model(SentenceEmbedding(model_name=args.model))
    except BaseException:
        index.close()
        raise
    return index


# ===========================================================================
# Subcommands
# ===========================================================================


def _index_files(index, args, documents, queries):
    options = {
        "text_field": args.text_field,
        "embedding_field": args.embedding_field,
        "store_int16_embeddings": args.store_int16,
        "store_int8_embeddings": args.store_int8,
        "store_int4_embeddings": args.store_int4,
        "store_full_embeddings": args.store_full,
    }
    if documents:
        print(f"dowsedb: indexing documents from {documents} -> {args.db}", file=sys.stderr)
        index.index_documents(
            documents,
            id_field=args.doc_id_field or args.id_field,
            lang_field=args.lang_field,
            **options,
        )
    if queries:
        print(f"dowsedb: indexing queries from {queries} -> {args.db}", file=sys.stderr)
        index.index_queries(queries, id_field=args.query_id_field or args.id_field, **options)


def cmd_index(args: argparse.Namespace) -> int:
    """Run the `dowsedb index` subcommand.

    Opens the target index and ingests documents and/or queries from the
    JSONL paths specified in `args`.

    Args:
        args (argparse.Namespace): Parsed CLI arguments for `index`.

    Returns:
        int: `0` on success, or `1` when neither `--documents` nor `--queries`
            was supplied.

    Raises:
        SystemExit: If `--sync-url` or `--auth-token` is set without
            `--backend libsql`.
        ValueError: If index options or input embeddings are invalid.
        KeyError: If an input row misses a required field.
        OSError: If an input file cannot be read.
    """
    if not args.documents and not args.queries:
        print("dowsedb index: nothing to do -- pass --documents and/or --queries", file=sys.stderr)
        return 1
    with _open_index(args) as index:
        _index_files(index, args, args.documents, args.queries)
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    """Run the `dowsedb optimize` subcommand.

    Compacts Tantivy full-text segments and memory-mapped vector/IVF sidecars
    for the target database.

    Args:
        args (argparse.Namespace): Parsed CLI arguments for `optimize`.

    Returns:
        int: `0` on success.

    Raises:
        SystemExit: If `--sync-url` or `--auth-token` is set without
            `--backend libsql`.
        sqlite3.OperationalError: If the database cannot be written.
    """
    with _open_index(args, attach_model=False) as index:
        index.optimize()
    return 0


def _search_options(args: argparse.Namespace) -> dict:
    return {
        "mode": args.mode,
        "top_k": args.top_k,
        "rerank": args.rerank,
        "precision": args.precision,
        "rerank_depth": args.rerank_depth,
        "candidate_limit": args.candidate_limit,
        "rrf_k": args.rrf_k,
        "nprobe": args.nprobe,
        "fuzzy": args.fuzzy,
        "prefix": args.prefix,
        "language": args.query_language,
    }


def cmd_search(args: argparse.Namespace) -> int:
    """Run the `dowsedb search` subcommand.

    Executes one query against the index and prints a JSON array of hits to
    standard output.

    Args:
        args (argparse.Namespace): Parsed CLI arguments for `search`.

    Returns:
        int: `0` on success.

    Raises:
        SystemExit: If `--sync-url` or `--auth-token` is set without
            `--backend libsql`.
        ValueError: If search options are invalid.
        RuntimeError: If dense search requires a missing vector index or model.
    """
    with _open_index(args) as index:
        results = index.search(args.query, **_search_options(args))
        _print_results(results)
    return 0


def cmd_batch_search(args: argparse.Namespace) -> int:
    """Run the `dowsedb batch-search` subcommand.

    Executes every stored query in the index and writes a 6-column TREC run
    file to `args.output`.

    Args:
        args (argparse.Namespace): Parsed CLI arguments for `batch-search`.

    Returns:
        int: `0` when a run file was written, or `1` when the index has no
            stored queries.

    Raises:
        SystemExit: If `--sync-url` or `--auth-token` is set without
            `--backend libsql`.
        ValueError: If search options are invalid or a query lacks required
            text or embeddings.
        RuntimeError: If dense search requires a missing vector index or model.
        OSError: If the TREC output file cannot be written.
    """
    with _open_index(args) as index:
        run = _run_batch_search(index, args)
    return 0 if run is not None else 1


def _run_batch_search(index: Index, args: argparse.Namespace):
    if len(index.queries) == 0:
        print(
            f"dowsedb: index {args.db!r} has no stored queries -- nothing to batch-search",
            file=sys.stderr,
        )
        return None
    print(
        f"dowsedb: batch-searching {len(index.queries)} stored queries "
        f"(mode={args.mode!r}, precision={args.precision!r}, rerank={args.rerank!r})",
        file=sys.stderr,
    )
    run = index.batch_search(**_search_options(args), include_documents=not args.scores_only)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    run.write_trec(out, tag=args.tag)
    n_hits = sum(len(hits) for hits in run.values())
    print(f"dowsedb: wrote {n_hits} results over {len(run)} queries to {out}", file=sys.stderr)
    return run


def cmd_auto(args: argparse.Namespace) -> int:
    """Run the environment-driven `dowsedb auto` pipeline.

    This is the default Docker command. It indexes any existing files at
    `args.documents` and `args.queries`, then answers `args.query` as JSON if
    supplied, or runs a batch search when queries are stored in the database.

    Args:
        args (argparse.Namespace): Parsed CLI arguments for `auto`.

    Returns:
        int: `0` on success (or when idle with nothing to do), or `1` if batch
            search fails to produce a run.

    Raises:
        SystemExit: If `--sync-url` or `--auth-token` is set without
            `--backend libsql`.
        ValueError: If indexing or search options are invalid.
        RuntimeError: If dense search requires a missing vector index or model.
        OSError: If input files cannot be read or output files cannot be
            written.
    """
    documents = args.documents if args.documents and Path(args.documents).is_file() else None
    queries = args.queries if args.queries and Path(args.queries).is_file() else None

    with _open_index(args) as index:
        _index_files(index, args, documents, queries)

        if args.query:
            results = index.search(args.query, **_search_options(args))
            _print_results(results)
            return 0

        if len(index.queries) > 0:
            return 0 if _run_batch_search(index, args) is not None else 1

        print(
            f"dowsedb: nothing to do -- {index!r}\n"
            "  Mount documents/queries JSONL at the paths given by --documents/--queries\n"
            "  (env: DOWSEDB_DOCUMENTS/DOWSEDB_QUERIES) to index them, set --query/DOWSEDB_QUERY\n"
            "  for a one-off search, or store queries first (`dowsedb index --queries ...`)\n"
            "  to enable a batch run. See `docker run --rm dowsedb --help`.",
            file=sys.stderr,
        )
        return 0


# ===========================================================================
# argparse wiring
# ===========================================================================


def _add_db_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        default=_env("DOWSEDB_DB", "index.db"),
        help="Path to the SQLite index file (env: DOWSEDB_DB; default: %(default)s)",
    )
    parser.add_argument(
        "--cache-dir",
        default=_env("DOWSEDB_CACHE_DIR"),
        help="Optional override directory for rebuildable Tantivy and vector sidecars "
        "(default: <db>.dowse; env: DOWSEDB_CACHE_DIR)",
    )
    parser.add_argument(
        "--backend",
        choices=["sqlite", "libsql"],
        default=_env("DOWSEDB_BACKEND", "sqlite"),
        help="Database backend (env: DOWSEDB_BACKEND; default: %(default)s)",
    )
    parser.add_argument(
        "--sync-url",
        default=_env("DOWSEDB_SYNC_URL"),
        help="Remote Turso/libSQL URL for embedded replica sync; requires --backend libsql "
        "(env: DOWSEDB_SYNC_URL)",
    )
    parser.add_argument(
        "--auth-token",
        default=_env("DOWSEDB_AUTH_TOKEN"),
        help="Auth token for --sync-url; requires --backend libsql (env: DOWSEDB_AUTH_TOKEN)",
    )
    parser.add_argument(
        "--wal",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DOWSEDB_WAL", False),
        help="Enable SQLite WAL journal mode + synchronous=NORMAL (env: DOWSEDB_WAL)",
    )
    parser.add_argument(
        "--warm-writer",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DOWSEDB_WARM_WRITER", False),
        help="Keep a reusable Tantivy writer open across commits (env: DOWSEDB_WARM_WRITER)",
    )
    lexical_threads_env = _env("DOWSEDB_LEXICAL_THREADS")
    parser.add_argument(
        "--lexical-threads",
        type=int,
        default=int(lexical_threads_env) if lexical_threads_env is not None else None,
        help="Override Tantivy indexing thread count (env: DOWSEDB_LEXICAL_THREADS)",
    )
    parser.add_argument(
        "--language",
        default=_env("DOWSEDB_LANGUAGE"),
        help="Lexical analyzer language: 'multilingual' (default) or a Snowball stemmer name/ISO code "
        "(env: DOWSEDB_LANGUAGE)",
    )
    parser.add_argument(
        "--languages",
        default=_env("DOWSEDB_LANGUAGES"),
        help="Comma-separated per-document stemming languages (e.g. 'en,de,fr,pt' or 'all') "
        "(env: DOWSEDB_LANGUAGES)",
    )


def _add_model_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=_env("DOWSEDB_MODEL"),
        help="sentence-transformers model name for on-the-fly embedding "
        "(env: DOWSEDB_MODEL). Omit to rely on precomputed embedding fields, "
        "or for lexical-only search.",
    )


def _add_field_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--id-field",
        default=_env("DOWSEDB_ID_FIELD", "id"),
        help="Id field used for both documents and queries, unless overridden by "
        "--doc-id-field/--query-id-field (env: DOWSEDB_ID_FIELD)",
    )
    parser.add_argument(
        "--doc-id-field",
        default=_env("DOWSEDB_DOC_ID_FIELD"),
        help="Id field for documents only, e.g. 'docid'; overrides --id-field (env: DOWSEDB_DOC_ID_FIELD)",
    )
    parser.add_argument(
        "--query-id-field",
        default=_env("DOWSEDB_QUERY_ID_FIELD"),
        help="Id field for queries only, e.g. 'qid'; overrides --id-field (env: DOWSEDB_QUERY_ID_FIELD)",
    )
    parser.add_argument(
        "--text-field", default=_env("DOWSEDB_TEXT_FIELD", "text"), help="env: DOWSEDB_TEXT_FIELD"
    )
    parser.add_argument(
        "--lang-field",
        default=_env("DOWSEDB_LANG_FIELD", "lang"),
        help="Document language field used with --languages (env: DOWSEDB_LANG_FIELD)",
    )
    parser.add_argument(
        "--embedding-field",
        default=_env("DOWSEDB_EMBEDDING_FIELD", "emb"),
        help="env: DOWSEDB_EMBEDDING_FIELD",
    )
    parser.add_argument(
        "--store-int16",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DOWSEDB_STORE_INT16", True),
        help="Store int16 vectors (default enabled). Use --no-store-int16 to omit them "
        "(env: DOWSEDB_STORE_INT16).",
    )
    parser.add_argument(
        "--store-full",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DOWSEDB_STORE_FULL", False),
        help="Also store full float32 vectors (default disabled; env: DOWSEDB_STORE_FULL).",
    )
    parser.add_argument(
        "--store-int8",
        action="store_true",
        default=_env_bool("DOWSEDB_STORE_INT8", False),
        help="Also store int8-quantized embeddings (env: DOWSEDB_STORE_INT8).",
    )
    parser.add_argument(
        "--store-int4",
        action="store_true",
        default=_env_bool("DOWSEDB_STORE_INT4", False),
        help="Also store int4-quantized embeddings (env: DOWSEDB_STORE_INT4).",
    )


def _add_scores_only(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scores-only",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DOWSEDB_SCORES_ONLY", True),
        help="Skip loading document payloads for TREC export (default enabled, env: DOWSEDB_SCORES_ONLY)",
    )


def _add_search_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rerank-depth",
        type=int,
        default=int(_env("DOWSEDB_RERANK_DEPTH", "200")),
        help="First-stage candidates available for reranking (env: DOWSEDB_RERANK_DEPTH)",
    )
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=int(_env("DOWSEDB_CANDIDATE_LIMIT", "50")),
        help="Results per branch for hybrid fusion (env: DOWSEDB_CANDIDATE_LIMIT)",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=int(_env("DOWSEDB_RRF_K", "60")),
        help="Reciprocal-rank fusion smoothing constant (env: DOWSEDB_RRF_K)",
    )
    parser.add_argument(
        "--mode",
        choices=["lexical", "semantic", "hybrid"],
        default=_env("DOWSEDB_MODE", "lexical"),
        help="env: DOWSEDB_MODE (default: %(default)s)",
    )
    parser.add_argument(
        "--precision",
        choices=["binary", "int4", "int8", "int16", "float"],
        default=_env("DOWSEDB_PRECISION", "binary"),
        help="Vector precision for mode=semantic/hybrid's semantic side "
        "(env: DOWSEDB_PRECISION, default: %(default)s)",
    )
    parser.add_argument(
        "--rerank",
        type=_rerank_type,
        default=_rerank_type(_env("DOWSEDB_RERANK", "none")),
        help="none, binary, int4, int8, int16, or float (env: DOWSEDB_RERANK, default: none)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=int(_env("DOWSEDB_TOP_K", "10")),
        help="env: DOWSEDB_TOP_K (default: %(default)s)",
    )
    nprobe_env = _env("DOWSEDB_NPROBE")
    parser.add_argument(
        "--nprobe",
        type=int,
        default=int(nprobe_env) if nprobe_env is not None else None,
        help="Optional approximate int16/float IVF search probes on large indexes; omit for exact search (env: DOWSEDB_NPROBE)",
    )
    parser.add_argument(
        "--fuzzy",
        type=_fuzzy_type,
        default=_fuzzy_type(_env("DOWSEDB_FUZZY", "0")),
        help="Fuzzy edit distance for lexical/hybrid search: false/0 (default), true/1, or 2 (env: DOWSEDB_FUZZY)",
    )
    parser.add_argument(
        "--prefix",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DOWSEDB_PREFIX", False),
        help="Enable prefix matching for lexical/hybrid search (env: DOWSEDB_PREFIX)",
    )
    parser.add_argument(
        "--query-language",
        default=_env("DOWSEDB_QUERY_LANGUAGE"),
        help="Optional query language hint when per-document --languages stemming is enabled "
        "(env: DOWSEDB_QUERY_LANGUAGE)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `argparse.ArgumentParser` for `dowsedb`.

    Reads `DOWSEDB_*` environment variables for default values so explicit CLI
    flags always override environment settings.

    Returns:
        argparse.ArgumentParser: Configured parser with `index`, `optimize`,
            `search`, `batch-search`, and `auto` subcommands.

    Raises:
        ValueError: If a numeric `DOWSEDB_*` environment variable cannot be
            parsed as an integer.
        argparse.ArgumentTypeError: If `DOWSEDB_RERANK` or `DOWSEDB_FUZZY`
            holds an invalid value.
    """
    parser = argparse.ArgumentParser(
        prog="dowsedb", description="Lexical, semantic, and hybrid search over a SQLite index."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index documents and/or queries into a database")
    _add_db_arg(p_index)
    _add_model_arg(p_index)
    _add_field_args(p_index)
    p_index.add_argument(
        "--documents", default=_env("DOWSEDB_DOCUMENTS"), help="JSONL path (env: DOWSEDB_DOCUMENTS)"
    )
    p_index.add_argument(
        "--queries", default=_env("DOWSEDB_QUERIES"), help="JSONL path (env: DOWSEDB_QUERIES)"
    )
    p_index.set_defaults(func=cmd_index)

    p_optimize = sub.add_parser(
        "optimize", help="Compact full-text segments and memmapped vector sidecars"
    )
    _add_db_arg(p_optimize)
    p_optimize.set_defaults(func=cmd_optimize)

    p_search = sub.add_parser("search", help="Run one ad-hoc query, print JSON results")
    _add_db_arg(p_search)
    _add_model_arg(p_search)
    _add_search_args(p_search)
    p_search.add_argument("query")
    p_search.set_defaults(func=cmd_search)

    p_batch = sub.add_parser("batch-search", help="Run every stored query, write a TREC run file")
    _add_db_arg(p_batch)
    _add_model_arg(p_batch)
    _add_scores_only(p_batch)
    _add_search_args(p_batch)
    p_batch.add_argument(
        "--output", default=_env("DOWSEDB_OUTPUT", "run.trec"), help="env: DOWSEDB_OUTPUT"
    )
    p_batch.add_argument("--tag", default=_env("DOWSEDB_TAG", "dowsedb"), help="env: DOWSEDB_TAG")
    p_batch.set_defaults(func=cmd_batch_search)

    p_auto = sub.add_parser(
        "auto",
        help="Environment-driven pipeline: index what's present, then batch-search or "
        "ad-hoc search (Docker image default)",
    )
    _add_db_arg(p_auto)
    _add_model_arg(p_auto)
    _add_field_args(p_auto)
    _add_scores_only(p_auto)
    _add_search_args(p_auto)
    p_auto.add_argument(
        "--documents",
        default=_env("DOWSEDB_DOCUMENTS", "documents.jsonl"),
        help="env: DOWSEDB_DOCUMENTS",
    )
    p_auto.add_argument(
        "--queries", default=_env("DOWSEDB_QUERIES", "queries.jsonl"), help="env: DOWSEDB_QUERIES"
    )
    p_auto.add_argument(
        "--query",
        default=_env("DOWSEDB_QUERY"),
        help="One-off ad-hoc query text (env: DOWSEDB_QUERY)",
    )
    p_auto.add_argument(
        "--output", default=_env("DOWSEDB_OUTPUT", "run.trec"), help="env: DOWSEDB_OUTPUT"
    )
    p_auto.add_argument("--tag", default=_env("DOWSEDB_TAG", "dowsedb"), help="env: DOWSEDB_TAG")
    p_auto.set_defaults(func=cmd_auto)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the selected subcommand.

    Args:
        argv (list[str] | None): Optional argument list. When `None`, reads
            `sys.argv[1:]`.

    Returns:
        int: Process exit code (`0` on success, non-zero on error).

    Raises:
        SystemExit: If argument parsing fails, `--help` is requested, or
            backend flags conflict.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
