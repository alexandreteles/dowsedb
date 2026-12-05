"""scrydb — lexical, semantic, and hybrid search built on SQLite."""

from .core import Index
from .models import Run, SearchResult, SentenceEmbedding
from .snapshot import Snapshot
from .storage.migration import MigrationRequiredError

__all__ = ["Index", "Run", "SearchResult", "SentenceEmbedding", "Snapshot", "MigrationRequiredError"]

try:
    from importlib.metadata import version as _version

    __version__ = _version("scrydb")
except Exception:  # pragma: no cover - package not installed
    __version__ = "0.0.0"
