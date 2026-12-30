"""dowsedb — lexical, semantic, and hybrid search built on SQLite and Tantivy."""

from .core import Index
from .models import Run, SearchResult, SentenceEmbedding

__all__ = ["Index", "Run", "SearchResult", "SentenceEmbedding"]

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _version

    __version__ = _version("dowsedb")
except PackageNotFoundError:  # pragma: no cover - package not installed
    __version__ = "0.0.0"
