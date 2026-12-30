"""Multilingual Tantivy analyzers, language routing, script folding, and custom tokenizer hooks.

This module defines `LexicalConfig`, supported Snowball stemmer languages,
Unicode NFC and script-folding helpers, CJK/Indic query segmentation, Tantivy
schema creation, tokenizer registration, and Python callable pre-tokenization.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import tantivy

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

STEMMER_LANGUAGES: tuple[str, ...] = (
    "arabic",
    "danish",
    "dutch",
    "english",
    "finnish",
    "french",
    "german",
    "greek",
    "hungarian",
    "italian",
    "norwegian",
    "portuguese",
    "romanian",
    "russian",
    "spanish",
    "swedish",
    "tamil",
    "turkish",
)
"""Canonical Tantivy Snowball stemmer language names supported by `dowsedb`."""

_STEMMER_SET = frozenset(STEMMER_LANGUAGES)

# ISO 639-1 / common aliases mapped to Tantivy's built-in Snowball stemmer names.
_LANGUAGE_ALIASES: dict[str, str] = {
    "ar": "arabic",
    "da": "danish",
    "nl": "dutch",
    "en": "english",
    "fi": "finnish",
    "fr": "french",
    "de": "german",
    "el": "greek",
    "hu": "hungarian",
    "it": "italian",
    "no": "norwegian",
    "nb": "norwegian",
    "nn": "norwegian",
    "pt": "portuguese",
    "ro": "romanian",
    "ru": "russian",
    "es": "spanish",
    "sv": "swedish",
    "ta": "tamil",
    "tr": "turkish",
}

_MULTILINGUAL_ALIASES = frozenset({"multilingual", "multi", "auto"})

# Same-UTF-8-byte-length folding for scripts not covered by Tantivy's Latin AsciiFoldingFilter.
_SCRIPT_FOLD_TABLE = str.maketrans(
    "ёЁάέήίόύώϊϋΐΰΆΈΉΊΌΎΏΪΫأإآٱى",
    "еЕαεηιουωιυιυΑΕΗΙΟΥΩΙΥااااي",
)

# Optional Arabic harakat/tashkeel/tatweel and Hebrew niqqud/cantillation marks.
# Indic matras/viramas, Thai/Lao/Khmer/Myanmar marks, and Japanese dakuten are intentionally preserved.
_OPTIONAL_MARKS_RE = re.compile(r"[\u0591-\u05c7\u0640\u064b-\u065f\u0670]+")

# Spaceless scripts (CJK + Thai/Lao/Myanmar/Khmer) and combining-mark Indic/Tibetan scripts.
_SPACELESS_RUN_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff]+"
)
_INDIC_RUN_RE = re.compile(r"[\u0900-\u0dff\u0f00-\u0fff]+")
_SPECIAL_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u0900-\u0dff\u0f00-\u0fff]"
)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

# Pure-Rust Tantivy regex for the secondary script field:
# - character unigrams for spaceless scripts (queried via bigram phrases + 1-char terms)
# - full words (letters + digits + combining marks) for Indic/Tibetan scripts
_SPECIAL_SCRIPT_TANTIVY_REGEX = (
    r"[\p{Han}\p{Hiragana}\p{Katakana}\u30FC\p{Thai}\p{Lao}\p{Khmer}\p{Myanmar}]"
    r"|[[\p{L}\p{N}\p{M}]&&[\u0900-\u0dff\u0f00-\u0fff]]+"
)
_INDIC_WORD_TANTIVY_REGEX = r"[\p{L}\p{N}\p{M}]+"

_MAX_TOKEN_BYTES = 128
_SCHEMA_FORMAT_VERSION = 2


def normalize_stemmer_language(value: str) -> str:
    """Resolve an ISO 639-1, BCP-47, or full language name to a Snowball stemmer.

    Args:
        value (str): Language name or tag (for example `"english"`, `"de"`, or
            `"pt-BR"`).

    Returns:
        str: Canonical stemmer name from `STEMMER_LANGUAGES`.

    Raises:
        ValueError: If `value` is empty or does not map to a supported stemmer.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Unsupported language {value!r}; expected one of {STEMMER_LANGUAGES}")
    cleaned = value.strip().lower().replace("_", "-")
    if cleaned in _STEMMER_SET:
        return cleaned
    primary = cleaned.split("-", 1)[0]
    if primary in _STEMMER_SET:
        return primary
    mapped = _LANGUAGE_ALIASES.get(primary)
    if mapped is not None:
        return mapped
    raise ValueError(
        f"Unsupported language {value!r}; expected 'multilingual' or one of {STEMMER_LANGUAGES}"
    )


def resolve_doc_language(value: object) -> str | None:
    """Map a document language tag to a Snowball stemmer name when possible.

    Args:
        value (object): Raw document language value (for example `"en-US"`,
            `"de"`, `"pt-BR"`, or `None`).

    Returns:
        str | None: Canonical stemmer name from `STEMMER_LANGUAGES`, or `None`
            when `value` is not a recognized language string.
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower().replace("_", "-")
    if not cleaned:
        return None
    if cleaned in _STEMMER_SET:
        return cleaned
    primary = cleaned.split("-", 1)[0]
    if primary in _STEMMER_SET:
        return primary
    return _LANGUAGE_ALIASES.get(primary)


@dataclass(frozen=True)
class LexicalConfig:
    """Serializable specification of an index's Tantivy schema and tokenizers.

    Attributes:
        mode (str): Analyzer mode: `"multilingual"`, `"language"`, or
            `"custom"`.
        language (str | None): Single Snowball stemmer language when
            `mode == "language"`.
        languages (tuple[str, ...]): Per-document Snowball stemmer languages
            when multilingual per-document stemming is active.
        custom_kind (str | None): `"analyzer"` for a `tantivy.TextAnalyzer` or
            `"callable"` for a Python tokenizer function when
            `mode == "custom"`.
    """

    mode: str = "multilingual"
    language: str | None = None
    languages: tuple[str, ...] = ()
    custom_kind: str | None = None

    def to_json(self) -> str:
        """Serialize this configuration to a canonical JSON string.

        Returns:
            str: Compact sorted-key JSON string persisted in `dowse_meta`.
        """
        payload = {
            "v": _SCHEMA_FORMAT_VERSION,
            "mode": self.mode,
            "language": self.language,
            "languages": list(self.languages),
            "custom_kind": self.custom_kind,
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> LexicalConfig:
        """Deserialize a `LexicalConfig` from JSON.

        Falls back to the default multilingual `LexicalConfig` if the schema
        format version does not match.

        Args:
            raw (str): Serialized JSON configuration string.

        Returns:
            LexicalConfig: Parsed configuration instance.

        Raises:
            json.JSONDecodeError: If `raw` is not valid JSON.
            KeyError: If a current-version payload misses `"mode"`.
        """
        data = json.loads(raw)
        if data.get("v") != _SCHEMA_FORMAT_VERSION:
            return cls()
        return cls(
            mode=data["mode"],
            language=data.get("language"),
            languages=tuple(data.get("languages") or ()),
            custom_kind=data.get("custom_kind"),
        )

    @property
    def uses_special_script_field(self) -> bool:
        """Return `True` when the schema includes the `text_cjk` script field.

        Returns:
            bool: `True` for built-in analyzers (`mode != "custom"`).
        """
        return self.mode != "custom"

    @property
    def is_callable_custom(self) -> bool:
        """Return `True` when a Python callable tokenizer is configured.

        Returns:
            bool: `True` when `mode == "custom"` and
                `custom_kind == "callable"`.
        """
        return self.mode == "custom" and self.custom_kind == "callable"

    def word_fields(self, query_language: str | None = None) -> list[str]:
        """Return Tantivy word field names to search for `query_language`.

        Args:
            query_language (str | None): Optional query language hint.

        Returns:
            list[str]: Ordered list of Tantivy text field names.

        Raises:
            ValueError: If `query_language` is neither a multilingual alias nor
                a supported Snowball stemmer language.
        """
        resolved = None
        if query_language is not None:
            cleaned = query_language.strip().lower() if isinstance(query_language, str) else ""
            if cleaned not in _MULTILINGUAL_ALIASES:
                resolved = normalize_stemmer_language(query_language)
        if self.mode == "custom" or not self.languages:
            return ["text"]
        if resolved is not None:
            return ["text", f"text_{resolved}"] if resolved in self.languages else ["text"]
        return ["text", *(f"text_{lang}" for lang in self.languages)]

    def field_boosts(self, fields: list[str]) -> dict[str, float] | None:
        """Return per-field BM25 boosts when querying multiple word fields.

        Boosts the base `"text"` field by `2.0` and language-specific stemmed
        fields by `1.0`.

        Args:
            fields (list[str]): Target word field names.

        Returns:
            dict[str, float] | None: Boost mapping, or `None` for single-field
                queries.
        """
        if len(fields) <= 1 or "text" not in fields:
            return None
        return {field: (2.0 if field == "text" else 1.0) for field in fields}


def build_lexical_config(
    *,
    language: str | None = None,
    languages: str | Iterable[str] | None = None,
    tokenizer: Any = None,
) -> tuple[LexicalConfig, object | None]:
    """Validate and resolve user analyzer options into a `LexicalConfig`.

    Args:
        language (str | None): `"multilingual"` or a single Snowball stemmer
            name or ISO 639-1 code.
        languages (str | Iterable[str] | None): Per-document stemming languages
            (`"all"`, comma-separated string, or iterable of language tags).
        tokenizer (Any): Custom `tantivy.TextAnalyzer` or Python callable.

    Returns:
        tuple[LexicalConfig, object | None]: Resolved `(config, custom_tok)`.

    Raises:
        ValueError: If mutually exclusive options are combined, `languages` is
            empty, or a language name is unsupported.
        TypeError: If `tokenizer` is neither a `tantivy.TextAnalyzer` nor
            callable.
    """
    if tokenizer is not None:
        if language is not None or languages is not None:
            raise ValueError("Cannot combine a custom tokenizer with language or languages")
        if isinstance(tokenizer, tantivy.TextAnalyzer):
            return LexicalConfig(mode="custom", custom_kind="analyzer"), tokenizer
        if callable(tokenizer):
            return LexicalConfig(mode="custom", custom_kind="callable"), tokenizer
        raise TypeError(
            "tokenizer must be a tantivy.TextAnalyzer or a callable taking text -> tokens"
        )

    resolved_languages: tuple[str, ...] = ()
    if languages is not None:
        if isinstance(languages, str):
            if languages.strip().lower() == "all":
                resolved_languages = STEMMER_LANGUAGES
            else:
                parts = [part.strip() for part in languages.split(",") if part.strip()]
                if not parts:
                    raise ValueError("languages must not be empty")
                resolved_languages = tuple(
                    sorted({normalize_stemmer_language(part) for part in parts})
                )
        else:
            items = list(languages)
            if not items:
                raise ValueError("languages must not be empty")
            resolved_languages = tuple(sorted({normalize_stemmer_language(item) for item in items}))

    if language is not None:
        cleaned = language.strip().lower() if isinstance(language, str) else ""
        if cleaned in _MULTILINGUAL_ALIASES:
            return LexicalConfig(mode="multilingual", languages=resolved_languages), None
        if resolved_languages:
            raise ValueError(
                "Pass either language=<single> for single-language stemming or "
                "languages=[...] for per-document multilingual stemming, not both"
            )
        return LexicalConfig(mode="language", language=normalize_stemmer_language(language)), None

    return LexicalConfig(mode="multilingual", languages=resolved_languages), None


def resolve_lexical_config(
    conn: Any,
    *,
    language: str | None = None,
    languages: str | Iterable[str] | None = None,
    tokenizer: Any = None,
    readonly: bool = False,
) -> tuple[LexicalConfig, object | None]:
    """Load, validate, and persist an index's `LexicalConfig`.

    On writable connections, saves new or updated configurations into
    `dowse_meta`. On read-only connections, checks that explicit options match
    the saved configuration.

    Args:
        conn (Any): Active SQLite or `libsql` connection.
        language (str | None): Optional single stemmer language or
            `"multilingual"`.
        languages (str | Iterable[str] | None): Optional per-document stemming
            languages.
        tokenizer (Any): Optional custom `tantivy.TextAnalyzer` or Python
            callable.
        readonly (bool): Prevent persisting config changes when `True`.

    Returns:
        tuple[LexicalConfig, object | None]: Active `(config, custom_tok)`.

    Raises:
        ValueError: If options are invalid, a read-only connection requests a
            different config than saved, or an index saved with a custom
            tokenizer is opened without passing `tokenizer=...`.
        TypeError: If `tokenizer` is neither a `tantivy.TextAnalyzer` nor
            callable.
    """
    from . import sqlite as sqlite_store

    saved_raw = sqlite_store.lexical_config(conn)
    saved = LexicalConfig.from_json(saved_raw) if saved_raw is not None else None
    explicit = language is not None or languages is not None or tokenizer is not None

    if explicit:
        config, custom_tok = build_lexical_config(
            language=language, languages=languages, tokenizer=tokenizer
        )
        if readonly:
            if saved is not None and saved != config:
                raise ValueError(
                    "Read-only index lexical configuration does not match the requested language/tokenizer options"
                )
            return config, custom_tok
        if saved != config:
            sqlite_store.set_lexical_config(conn, config.to_json())
        return config, custom_tok

    if saved is not None:
        if saved.mode == "custom":
            hint = (
                ""
                if readonly
                else " (or pass language='multilingual' to rebuild with a built-in analyzer)"
            )
            raise ValueError(
                f"This index uses a custom tokenizer; pass tokenizer=... to open it{hint}"
            )
        return saved, None

    config = LexicalConfig()
    if not readonly:
        sqlite_store.set_lexical_config(conn, config.to_json(), overwrite=False)
    return config, None


def fold_text(text: str) -> str:
    """Normalize text for multilingual lexical indexing and querying.

    Fast-paths ASCII text, normalizes NFD to NFC, folds Greek tonos, Russian
    `ё`, and Arabic alef variants, and removes optional Arabic harakat and
    Hebrew niqqud while keeping Indic, CJK, and Thai marks intact.

    Args:
        text (str): Input string.

    Returns:
        str: Folded Unicode text string.
    """
    if not text or text.isascii():
        return text
    if not unicodedata.is_normalized("NFC", text):
        text = unicodedata.normalize("NFC", text)
    folded = text.translate(_SCRIPT_FOLD_TABLE)
    if _OPTIONAL_MARKS_RE.search(folded):
        folded = _OPTIONAL_MARKS_RE.sub("", folded)
    return folded


def has_special_script(text: str) -> bool:
    """Return `True` if `text` contains CJK, spaceless SE Asian, or Indic scripts.

    Args:
        text (str): Input text string.

    Returns:
        bool: `True` when `text` requires the `text_cjk` field.
    """
    return not text.isascii() and _SPECIAL_SCRIPT_RE.search(text) is not None


def _clean_indic_runs(text: str) -> list[str]:
    """Split Indic/Tibetan blocks on punctuation while keeping combining marks attached to words."""
    words: list[str] = []
    for match in _INDIC_RUN_RE.finditer(text):
        chunk = match.group(0)
        buf: list[str] = []
        for ch in chunk:
            if unicodedata.category(ch)[0] in ("L", "N", "M"):
                buf.append(ch)
            elif buf:
                words.append("".join(buf))
                buf.clear()
        if buf:
            words.append("".join(buf))
    return words


def split_query_segments(text: str) -> tuple[list[str], list[str], list[str]]:
    """Split `text` into `(word_terms, spaceless_runs, indic_words)` after folding.

    Args:
        text (str): Raw query or document string.

    Returns:
        tuple[list[str], list[str], list[str]]: Word tokens, spaceless CJK/SE
            Asian runs, and Indic/Tibetan words.
    """
    folded = fold_text(text)
    if folded.isascii():
        return _WORD_RE.findall(folded), [], []
    spaceless_runs = _SPACELESS_RUN_RE.findall(folded)
    indic_words = _clean_indic_runs(folded)
    if spaceless_runs or indic_words:
        masked = _SPACELESS_RUN_RE.sub(" ", folded)
        masked = _INDIC_RUN_RE.sub(" ", masked)
        word_terms = _WORD_RE.findall(masked)
    else:
        word_terms = _WORD_RE.findall(folded)
    return word_terms, spaceless_runs, indic_words


def _build_word_analyzer(stemmer_language: str | None = None) -> tantivy.TextAnalyzer:
    # Tamil uses combining pulli/vowel marks that SimpleTokenizer would split mid-word.
    base_tokenizer = (
        tantivy.Tokenizer.regex(_INDIC_WORD_TANTIVY_REGEX)
        if stemmer_language == "tamil"
        else tantivy.Tokenizer.simple()
    )
    # AsciiFolding BEFORE lowercase ensures Turkish 'İ' folds cleanly to 'i' (not 'i\u0307')
    # and keeps accented/unaccented queries producing identical Snowball stems.
    builder = (
        tantivy.TextAnalyzerBuilder(base_tokenizer)
        .filter(tantivy.Filter.remove_long(_MAX_TOKEN_BYTES))
        .filter(tantivy.Filter.ascii_fold())
        .filter(tantivy.Filter.lowercase())
    )
    if stemmer_language is not None:
        builder = builder.filter(tantivy.Filter.stemmer(stemmer_language))
    return builder.build()


def _build_special_script_analyzer() -> tantivy.TextAnalyzer:
    return (
        tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.regex(_SPECIAL_SCRIPT_TANTIVY_REGEX))
        .filter(tantivy.Filter.remove_long(_MAX_TOKEN_BYTES))
        .filter(tantivy.Filter.lowercase())
        .build()
    )


def build_schema(config: LexicalConfig) -> tantivy.Schema:
    """Build the Tantivy schema matching `config`.

    Args:
        config (LexicalConfig): Active lexical configuration.

    Returns:
        tantivy.Schema: Tantivy schema with `id`, `text`, optional `text_cjk`,
            and per-language `text_<lang>` fields.
    """
    builder = tantivy.SchemaBuilder()
    builder.add_text_field("id", stored=True, tokenizer_name="raw")
    if config.mode == "custom":
        tok_name = "raw" if config.custom_kind == "callable" else "dowse_custom"
        builder.add_text_field("text", stored=False, tokenizer_name=tok_name)
        return builder.build()

    text_tok = f"dowse_stem_{config.language}" if config.mode == "language" else "dowse_multi"
    # Raw document text already lives in SQLite documents.payload; avoid duplicating it on disk.
    builder.add_text_field("text", stored=False, tokenizer_name=text_tok)
    builder.add_text_field("text_cjk", stored=False, tokenizer_name="dowse_cjk")
    for lang in config.languages:
        builder.add_text_field(f"text_{lang}", stored=False, tokenizer_name=f"dowse_stem_{lang}")
    return builder.build()


def register_tokenizers(
    index: tantivy.Index, config: LexicalConfig, custom_tokenizer: Any = None
) -> None:
    """Register every Tantivy analyzer required by `config` on `index`.

    Args:
        index (tantivy.Index): Tantivy index instance.
        config (LexicalConfig): Active lexical configuration.
        custom_tokenizer (Any): Custom `tantivy.TextAnalyzer` required when
            `config.custom_kind == "analyzer"`.

    Raises:
        ValueError: If `config` requires a custom `tantivy.TextAnalyzer` and
            `custom_tokenizer` is not one.
    """
    if config.mode == "custom":
        if config.custom_kind == "analyzer":
            if not isinstance(custom_tokenizer, tantivy.TextAnalyzer):
                raise ValueError(
                    "Custom tantivy.TextAnalyzer must be passed via tokenizer=... to open this index"
                )
            index.register_tokenizer("dowse_custom", custom_tokenizer)
        return

    if config.mode == "language":
        assert config.language is not None
        index.register_tokenizer(
            f"dowse_stem_{config.language}", _build_word_analyzer(config.language)
        )
    else:
        index.register_tokenizer("dowse_multi", _build_word_analyzer(None))

    index.register_tokenizer("dowse_cjk", _build_special_script_analyzer())
    for lang in config.languages:
        index.register_tokenizer(f"dowse_stem_{lang}", _build_word_analyzer(lang))


def create_index(
    schema: tantivy.Schema,
    config: LexicalConfig,
    custom_tokenizer: Any = None,
    path: str | Path | None = None,
) -> tantivy.Index:
    """Create a Tantivy index and register every analyzer required by `config`.

    Args:
        schema (tantivy.Schema): Tantivy schema built for `config`.
        config (LexicalConfig): Active lexical configuration.
        custom_tokenizer (Any): Optional custom tokenizer matching `config`.
        path (str | Path | None): On-disk directory path, or `None` for an
            in-memory Tantivy index.

    Returns:
        tantivy.Index: Newly created Tantivy index with registered tokenizers.

    Raises:
        ValueError: If `config` requires a custom `tantivy.TextAnalyzer` that
            was not provided.
    """
    index = tantivy.Index(schema) if path is None else tantivy.Index(schema, path=str(path))
    register_tokenizers(index, config, custom_tokenizer)
    return index


def open_index(
    path: str | Path, config: LexicalConfig, custom_tokenizer: Any = None
) -> tantivy.Index:
    """Open an existing on-disk Tantivy index and register required analyzers.

    Args:
        path (str | Path): Directory containing the Tantivy index files.
        config (LexicalConfig): Active lexical configuration.
        custom_tokenizer (Any): Optional custom tokenizer matching `config`.

    Returns:
        tantivy.Index: Opened Tantivy index with registered tokenizers.

    Raises:
        ValueError: If `config` requires a custom `tantivy.TextAnalyzer` that
            was not provided.
    """
    index = tantivy.Index.open(str(path))
    register_tokenizers(index, config, custom_tokenizer)
    return index


def pre_tokenize(text: str, custom_fn: Callable[[str], Any]) -> tantivy.PreTokenizedString:
    """Convert Python tokenizer callable output into a `tantivy.PreTokenizedString`.

    Accepts callables that return a `tantivy.PreTokenizedString`, an iterable
    of `tantivy.Token`, an iterable of `(token_text, byte_start, byte_end)`
    tuples, or an iterable of token strings (for which UTF-8 byte offsets are
    located greedily).

    Args:
        text (str): Input document or query text.
        custom_fn (Callable[[str], Any]): User-supplied tokenizer callable.

    Returns:
        tantivy.PreTokenizedString: Pre-tokenized text with UTF-8 byte offsets.
    """
    raw = custom_fn(text)
    if isinstance(raw, tantivy.PreTokenizedString):
        return raw

    tokens: list[tantivy.Token] = []
    text_lower = text.lower()
    lower_to_orig: list[int] | None = None
    orig_to_lower: list[int] | None = None
    if len(text_lower) != len(text):
        lower_to_orig = []
        orig_to_lower = [0] * (len(text) + 1)
        for idx, ch in enumerate(text):
            orig_to_lower[idx] = len(lower_to_orig)
            lower_to_orig.extend([idx] * len(ch.lower()))
        orig_to_lower[len(text)] = len(lower_to_orig)
        lower_to_orig.append(len(text))
    char_cursor = 0
    byte_cursor = 0

    for item in raw:
        if isinstance(item, tantivy.Token):
            tokens.append(item)
            continue
        if isinstance(item, tuple) and len(item) == 3:
            tok_text, byte_start, byte_end = item
            if tok_text:
                tokens.append(
                    tantivy.Token(
                        text=str(tok_text),
                        position=len(tokens),
                        char_offset_from=int(byte_start),
                        char_offset_to=int(byte_end),
                    )
                )
            continue
        tok_text = str(item)
        if not tok_text:
            continue
        # Greedily locate UTF-8 byte offsets in O(N) for highlighting/snippets.
        found = text.find(tok_text, char_cursor)
        match_end = found + len(tok_text) if found != -1 else -1
        if found == -1:
            tok_lower = tok_text.lower()
            if lower_to_orig is None or orig_to_lower is None:
                found = text_lower.find(tok_lower, char_cursor)
                if found != -1:
                    match_end = found + len(tok_lower)
            else:
                low_found = text_lower.find(tok_lower, orig_to_lower[char_cursor])
                if low_found != -1:
                    found = lower_to_orig[low_found]
                    match_end = lower_to_orig[low_found + len(tok_lower)]
                    if match_end == found and tok_lower:
                        match_end = min(len(text), found + 1)
        if found != -1:
            byte_start = byte_cursor + len(text[char_cursor:found].encode("utf-8"))
            byte_end = byte_start + len(text[found:match_end].encode("utf-8"))
            char_cursor = match_end
            byte_cursor = byte_end
        else:
            byte_start = byte_cursor
            byte_end = byte_cursor
        tokens.append(
            tantivy.Token(
                text=tok_text,
                position=len(tokens),
                char_offset_from=byte_start,
                char_offset_to=byte_end,
            )
        )
    return tantivy.PreTokenizedString(text, tokens)


def build_document(
    doc_id: str,
    text: str,
    config: LexicalConfig,
    *,
    doc_lang: str | None = None,
    custom_tokenizer: Any = None,
) -> tantivy.Document:
    """Build a `tantivy.Document` populated according to `config` and `doc_lang`.

    Args:
        doc_id (str): External document ID.
        text (str): Document text to index.
        config (LexicalConfig): Active lexical configuration.
        doc_lang (str | None): Optional per-document language tag.
        custom_tokenizer (Any): Custom callable tokenizer when
            `config.is_callable_custom` is `True`.

    Returns:
        tantivy.Document: Document ready for `IndexWriter.add_document`.
    """
    if config.mode == "custom":
        if config.custom_kind == "callable":
            assert callable(custom_tokenizer)
            doc = tantivy.Document(id=doc_id)
            doc.add_pre_tokenized_text("text", pre_tokenize(text, custom_tokenizer))
            return doc
        return tantivy.Document(id=doc_id, text=text)

    folded = fold_text(text)
    fields: dict[str, str] = {"id": doc_id, "text": folded}
    if has_special_script(folded):
        fields["text_cjk"] = folded
    if config.languages and doc_lang is not None:
        resolved = resolve_doc_language(doc_lang)
        if resolved in config.languages:
            fields[f"text_{resolved}"] = folded
    return tantivy.Document(**fields)
