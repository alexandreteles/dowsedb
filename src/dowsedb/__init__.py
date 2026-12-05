"""dowsedb — lexical, semantic, and hybrid search built on SQLite and Tantivy."""

from .core import Index
from .models import Run, SearchResult, SentenceEmbedding
from .snapshot import Snapshot

__all__ = ["Index", "Run", "SearchResult", "SentenceEmbedding", "Snapshot"]

try:
    from importlib.metadata import version as _version

    __version__ = _version("dowsedb")
except Exception:  # pragma: no cover - package not installed
    __version__ = "0.0.0"
