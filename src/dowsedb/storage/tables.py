"""Read-only collection mapping views and source-row normalization.

This module exposes `PayloadTable` and `EmbeddingTable`, which back
`Index.documents`, `Index.queries`, and the `Index.*_embeddings*` properties,
plus `rows_from` and `index_records` for normalizing indexing inputs.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..search.precision import NUMPY_DTYPE
from .sqlite import iter_cursor, table_exists

if TYPE_CHECKING:
    import sqlite3


class PayloadTable(Mapping[str, dict[str, Any]]):
    """Read-only `{id: payload_dict}` view over a SQLite payload table.

    Backs `Index.documents` and `Index.queries`.
    """

    def __init__(
        self, conn: sqlite3.Connection, table: str, decode: Callable[[Any], dict[str, Any]]
    ) -> None:
        """Create a mapping view for a `(id, payload)` table.

        Args:
            conn (sqlite3.Connection): Active SQLite or `libsql` connection.
            table (str): SQLite table name (`"documents"` or `"queries"`).
            decode (Callable[[Any], dict[str, Any]]): JSON payload decoder.
        """
        self._decode = decode
        self._conn = conn
        self._table = table

    def __getitem__(self, item_id: str) -> dict[str, Any]:
        """Return the decoded JSON payload for `item_id`.

        Args:
            item_id (str): External document or query ID.

        Returns:
            dict[str, Any]: Decoded payload dictionary.

        Raises:
            KeyError: If `item_id` does not exist in the table.
        """
        cursor = self._conn.execute(
            f"SELECT payload FROM {self._table} WHERE id = ?", (str(item_id),)
        )
        row = cursor.fetchone()
        if row is None:
            raise KeyError(item_id)
        return self._decode(row[0])

    def __iter__(self) -> Iterator[str]:
        """Yield stored external IDs in SQLite scan order.

        Yields:
            str: External document or query ID.
        """
        cursor = self._conn.execute(f"SELECT id FROM {self._table}")
        for (item_id,) in iter_cursor(cursor):
            yield item_id

    def __len__(self) -> int:
        """Return the number of stored rows.

        Returns:
            int: Row count in the table.
        """
        return self._conn.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0]

    def __repr__(self) -> str:
        """Return a summary string showing table name and row count.

        Returns:
            str: String representation of this table view.
        """
        return f"<{self._table}: {len(self)} items>"


class EmbeddingTable(Mapping[str, np.ndarray]):
    """Read-only `{id: numpy.ndarray}` view over one vector precision table.

    Joins `vec_<collection>_<precision>` back to `<collection>` by `rowid`.
    When the underlying vector table does not exist yet, this mapping acts as
    an empty mapping instead of raising an error.

    Precision dtypes:
        - `"binary"`: Packed bits (`numpy.uint8`).
        - `"int4"`: Packed signed 4-bit nibbles (`numpy.uint8`).
        - `"int8"`: Signed 8-bit integers (`numpy.int8`).
        - `"int16"`: Signed 16-bit integers (`numpy.int16`).
        - `"float"`: Full-precision floats (`numpy.float32`).
    """

    def __init__(self, conn: sqlite3.Connection, collection: str, precision: str) -> None:
        """Create a mapping view for one collection and vector precision.

        Args:
            conn (sqlite3.Connection): Active SQLite or `libsql` connection.
            collection (str): Parent table name (`"documents"` or `"queries"`).
            precision (str): Canonical vector precision name.

        Raises:
            KeyError: If `precision` is not a recognized precision name.
        """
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
        """Return the stored embedding array for `item_id`.

        Args:
            item_id (str): External document or query ID.

        Returns:
            numpy.ndarray: 1-D array with dtype matching this table's precision.

        Raises:
            KeyError: If `item_id` has no stored vector at this precision.
        """
        blob = self._get_blob(item_id)
        if blob is None:
            raise KeyError(item_id)
        return np.frombuffer(blob, dtype=self._dtype)

    def __iter__(self) -> Iterator[str]:
        """Yield external IDs that have a stored vector at this precision.

        Yields:
            str: External document or query ID.
        """
        if not self._exists():
            return
        cursor = self._conn.execute(
            f"SELECT d.id FROM {self._collection} d JOIN {self._vec_table} v ON d.rowid = v.rowid"
        )
        for (item_id,) in iter_cursor(cursor):
            yield item_id

    def __len__(self) -> int:
        """Return the count of stored vectors at this precision.

        Returns:
            int: Vector count (`0` when the vector table does not exist).
        """
        if not self._exists():
            return 0
        return self._conn.execute(
            f"SELECT COUNT(*) FROM {self._collection} d JOIN {self._vec_table} v ON d.rowid = v.rowid"
        ).fetchone()[0]

    def __repr__(self) -> str:
        """Return a summary string showing vector table name and item count.

        Returns:
            str: String representation of this embedding table view.
        """
        return f"<{self._vec_table}: {len(self)} items>"


def rows_from(
    source: str | Path | Iterable[dict[str, Any]], decode: Callable[[str], dict[str, Any]]
) -> Iterator[dict[str, Any]]:
    """Yield dictionary rows from a JSONL file, DataFrame, or row iterable.

    Args:
        source (str | Path | Iterable[dict[str, Any]]): Path to a UTF-8 JSONL
            file, a pandas DataFrame, or any iterable of dict-like rows.
        decode (Callable[[str], dict[str, Any]]): Line decoder used for JSONL
            input.

    Yields:
        dict[str, Any]: One dictionary row per input record.

    Raises:
        ValueError: If a DataFrame input contains duplicate column names.
        TypeError: If `source` is not a path, DataFrame, or iterable.
        OSError: If a JSONL file cannot be opened or read.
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
    rows: Iterable[Mapping[str, Any]],
    id_field: str,
    text_field: str,
    embedding_field: str,
    is_query: bool,
    lang_field: str | None = None,
) -> Iterator[tuple[str, tuple[str, str | None, Any, str | None]]]:
    """Normalize raw input rows into `(item_id, (payload_json, text, vector, doc_lang))`.

    Removes `embedding_field` from the stored JSON payload so embeddings are
    persisted only in vector tables.

    Args:
        rows (Iterable[Mapping[str, Any]]): Input row mappings.
        id_field (str): Required external ID field name.
        text_field (str): Text field name (required for documents, optional for
            queries).
        embedding_field (str): Optional precomputed embedding field name.
        is_query (bool): `True` when normalizing query rows, `False` for
            document rows.
        lang_field (str | None): Optional language tag field name for documents.

    Yields:
        tuple[str, tuple[str, str | None, Any, str | None]]: Normalized ID and
            `(payload_json, text, vector, doc_lang)` tuple.

    Raises:
        KeyError: If a row misses `id_field`, or if a document row misses
            `text_field`.
    """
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
