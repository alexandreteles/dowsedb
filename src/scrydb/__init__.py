"""scrydb — lexical, semantic, and hybrid search built on SQLite."""

from ._migration import MigrationRequiredError
from .core import Index, Run, SearchResult, SentenceEmbedding
from .snapshot import Snapshot

__all__ = ["Index", "Run", "SearchResult", "SentenceEmbedding", "Snapshot", "MigrationRequiredError"]

try:
    from importlib.metadata import version as _version

    __version__ = _version("scrydb")
except Exception:  # pragma: no cover - package not installed
    __version__ = "0.0.0"
