"""Read-only collection mapping views and source-row normalization."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..search.precision import NUMPY_DTYPE
from .sqlite import iter_cursor, table_exists

if TYPE_CHECKING:
    import sqlite3


class PayloadTable(Mapping):
    """Read-only ``{id: payload_dict}`` view over a ``(id, payload)`` table."""

    def __init__(self, conn: sqlite3.Connection, table: str, decode):
        self._decode = decode
        self._conn = conn
        self._table = table

    def __getitem__(self, item_id: str) -> dict:
        cursor = self._conn.execute(
            f"SELECT payload FROM {self._table} WHERE id = ?", (str(item_id),)
        )
        row = cursor.fetchone()
        if row is None:
            raise KeyError(item_id)
        return self._decode(row[0])

    def __iter__(self) -> Iterator[str]:
        cursor = self._conn.execute(f"SELECT id FROM {self._table}")
        for (item_id,) in iter_cursor(cursor):
            yield item_id

    def __len__(self) -> int:
        return self._conn.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0]

    def __repr__(self) -> str:
        return f"<{self._table}: {len(self)} items>"


class EmbeddingTable(Mapping):
    """Read-only ``{id: np.ndarray}`` view over a precision's embedding table,
    joined back to its parent ``documents``/``queries`` table by rowid.

    *precision* is ``"binary"`` (packed bits, ``np.uint8``), ``"int4"``
    (packed 4-bit nibbles, ``np.uint8``), ``"int8"`` (``np.int8``), ``"int16"``
    (``np.int16``), or ``"float"`` (full-precision, ``np.float32``). If the
    underlying table hasn't been created yet (nothing has been indexed at
    that precision), this behaves as an empty mapping rather than raising.
    """

    def __init__(self, conn: sqlite3.Connection, collection: str, precision: str):
        self._conn = conn
        self._collection = collection
        self._precision = precision
        self._vec_table = f"vec_{collection}_{precision}"
        self._dtype = NUMPY_DTYPE[precision]

    def _exists(self) -> bool:
        return table_exists(self._conn, self._vec_table)

    def _get_blob(self, item_id: str) -> bytes | None:
        if not self._exists():
            return None
        cursor = self._conn.execute(
            f"""
            SELECT v.embedding FROM {self._vec_table} v
            JOIN {self._collection} d ON d.rowid = v.rowid
            WHERE d.id = ?
            """,
            (str(item_id),),
        )
        row = cursor.fetchone()
        return row[0] if row is not None else None

    def __getitem__(self, item_id: str) -> np.ndarray:
        blob = self._get_blob(item_id)
        if blob is None:
            raise KeyError(item_id)
        return np.frombuffer(blob, dtype=self._dtype)

    def __iter__(self) -> Iterator[str]:
        if not self._exists():
            return
        cursor = self._conn.execute(
            f"SELECT d.id FROM {self._collection} d JOIN {self._vec_table} v ON d.rowid = v.rowid"
        )
        for (item_id,) in iter_cursor(cursor):
            yield item_id

    def __len__(self) -> int:
        if not self._exists():
            return 0
        return self._conn.execute(
            f"SELECT COUNT(*) FROM {self._collection} d JOIN {self._vec_table} v ON d.rowid = v.rowid"
        ).fetchone()[0]

    def __repr__(self) -> str:
        return f"<{self._vec_table}: {len(self)} items>"


def rows_from(source: str | Path | Iterable[dict], decode) -> Iterator[dict]:
    """Yield dict rows from *source*.

    *source* may be a path to a UTF-8 JSONL file, or any iterable of
    dict-like rows — a list of dicts, a generator, a HuggingFace
    ``Dataset``/streaming dataset (both iterate as dict rows already), a
    pandas DataFrame (its columns supply the field names), and so on.
    """
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8") as lines:
            yield from (decode(line) for line in lines if line.strip())
        return
    if hasattr(source, "columns") and callable(getattr(source, "itertuples", None)):
        columns = list(source.columns)
        if len(set(columns)) != len(columns):
            raise ValueError("DataFrame input must have unique column names")
        for values in source.itertuples(index=False, name=None):
            yield dict(zip(columns, values, strict=True))
        return
    if isinstance(source, Iterable):
        yield from source
        return
    raise TypeError(
        f"Unsupported source: {source!r}. Pass a path to a JSONL file or an "
        "iterable of dict-like rows."
    )


def index_records(
    rows,
    id_field: str,
    text_field: str,
    embedding_field: str,
    is_query: bool,
    lang_field: str | None = None,
):
    """Extract normalized ``(item_id, (payload_json, text, vector, doc_lang))`` tuples from input rows."""
    for row in rows:
        if id_field not in row:
            raise KeyError(f"Missing id field: {id_field!r}")
        if not is_query and text_field not in row:
            raise KeyError(f"Missing text field: {text_field!r}")
        text = row.get(text_field)
        if not is_query:
            text = "" if text is None else str(text)
        elif text is not None:
            text = str(text)
        doc_lang = None
        if not is_query and lang_field:
            raw_lang = row.get(lang_field)
            if raw_lang is not None:
                doc_lang = str(raw_lang)
        payload = dict(row)
        vector = payload.pop(embedding_field, None)
        yield str(row[id_field]), (json.dumps(payload, ensure_ascii=False), text, vector, doc_lang)
