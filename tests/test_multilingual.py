import json
import shutil
import sqlite3
import unicodedata

import pytest
import tantivy

from dowsedb import Index
from dowsedb.cli import main as cli_main


def test_multilingual_default_diacritics_ligatures_nfd_and_scripts(tmp_path):
    db_path = tmp_path / "refs.db"
    nfd_fr = unicodedata.normalize("NFD", "Études sur les réseaux — naïve résumé")
    docs = [
        {
            "id": "de",
            "text": "Schrödinger über Quantenmechanik in Österreich (Müller, Straße 1935)",
        },
        {"id": "fr", "text": nfd_fr},
        {"id": "pt", "text": "Análise de computação em São Paulo por José Conceição"},
        {"id": "pl", "text": "Łódź i Kraków — Østergaard, Ångström, Erdős, Dvořák"},
        {"id": "tr", "text": "İstanbul ve Türkiye: büyük çalışmalar"},
        {"id": "vi", "text": "Xử lý ngôn ngữ tự nhiên (tiếng Việt)"},
        {
            "id": "pdf",
            "text": "PDF ligatures: ﬁlter ﬂow diﬀerent ＡＩ ２０２４ DOI 10.1038/s41586-021-03819-2",
        },
        {"id": "el", "text": "Μελέτη νευρωνικών δικτύων στην Αθήνα"},
        {"id": "ru", "text": "Исследование ёжиков в Москве"},
        {"id": "ar", "text": "دراسة الشَّبَكات العصبية في إسلام"},
        {"id": "he", "text": "מֶחְקָר רְשָׁתוֹת עצביות"},
        {"id": "zh1", "text": "2024年自然语言处理与深度学习研究 (Transformer)"},
        {"id": "zh2", "text": "黑猫警长的故事"},
        {"id": "zh3", "text": "语言学与言语行为分析"},
        {"id": "ja", "text": "自然言語処理とディープラーニングの研究について"},
        {"id": "ko", "text": "자연어 처리 및 딥러닝 연구 논문"},
        {"id": "th", "text": "การประมวลผลภาษาธรรมชาติและการเรียนรู้เชิงลึก"},
        {"id": "hi", "text": "प्राकृतिक भाषा प्रसंस्करण और गहन शिक्षण।"},
    ]

    with Index.open(db_path) as idx:
        idx.index_documents(docs)

        # Latin accents, ligatures, NFD, Turkish İ, Vietnamese, fullwidth ASCII, DOIs
        assert [r.id for r in idx.search("Schrodinger Muller strasse")] == ["de"]
        assert [r.id for r in idx.search("Etudes reseaux naive resume")] == ["fr"]
        assert [r.id for r in idx.search("Analise computacao Sao Paulo Conceicao")] == ["pt"]
        assert [r.id for r in idx.search("Lodz Ostergaard Angstrom Erdos Dvorak")] == ["pl"]
        assert [r.id for r in idx.search("Istanbul Turkiye calismalar")] == ["tr"]
        assert [r.id for r in idx.search("tieng Viet ngon ngu")] == ["vi"]
        assert [r.id for r in idx.search("filter flow different AI 2024 s41586")] == ["pdf"]

        # Greek tonos, Russian ё/е, Arabic tashkeel/alef, Hebrew niqqud
        assert [r.id for r in idx.search("μελετη αθηνα")] == ["el"]
        assert [r.id for r in idx.search("ежиков москве")] == ["ru"]
        assert [r.id for r in idx.search("الشبكات اسلام")] == ["ar"]
        assert [r.id for r in idx.search("מחקר רשתות")] == ["he"]

        # CJK (exact, unspaced multi-word, single char, order check), Japanese, Korean, Thai, Hindi
        assert idx.search("自然语言")[0].id == "zh1"
        assert idx.search("自然语言处理深度学习")[0].id == "zh1"
        assert [r.id for r in idx.search("猫")] == ["zh2"]
        assert [r.id for r in idx.search("言语")] == ["zh3"]
        assert [r.id for r in idx.search("ディープラーニング")] == ["ja"]
        assert [r.id for r in idx.search("딥러닝")] == ["ko"]
        assert [r.id for r in idx.search("ภาษาธรรมชาติ")] == ["th"]
        assert [r.id for r in idx.search("प्राकृतिक भाषा")] == ["hi"]
        assert idx.search("2024 Transformer 深度学习")[0].id == "zh1"

        # Highlight/snippet merge adjacent CJK spans and preserve original Greek/Russian/Latin accents.
        zh_hl = idx.highlight("自然语言")[0]
        assert zh_hl.id == "zh1"
        assert "<b>自然语言</b>" in zh_hl.highlight
        zh_snip = idx.snippet("自然语言", max_tokens=6)[0]
        assert "<b>自然语言</b>" in zh_snip.snippet
        el_hl = idx.highlight("μελετη")[0]
        assert "<b>Μελέτη</b>" in el_hl.highlight
        ru_hl = idx.highlight("ежиков")[0]
        assert "<b>ёжиков</b>" in ru_hl.highlight
        hi_hl = idx.highlight("प्राकृतिक")[0]
        assert "<b>प्राकृतिक</b>" in hi_hl.highlight


def test_per_document_languages_single_language_persistence_and_readonly(tmp_path):
    db_path = tmp_path / "library.db"
    docs = [
        {"id": "en1", "text": "Running studies on neural networks", "language": "en-US"},
        {"id": "de1", "text": "Forschungen über Quantenmechanik von Müller", "language": "de-DE"},
        {"id": "pt1", "text": "Estudos sobre computação científica", "language": "pt-BR"},
        {"id": "ja1", "text": "自然言語処理の研究", "language": "ja"},
        {"id": "xx1", "text": "Untagged note on networks"},
    ]

    with Index.open(db_path, languages=("en", "de", "pt-BR")) as idx:
        idx.index_documents(docs, lang_field="language")
        assert [r.id for r in idx.search("study")] == ["en1"]
        assert [r.id for r in idx.search("Forschung")] == ["de1"]
        assert [r.id for r in idx.search("computacao")] == ["pt1"]
        assert [r.id for r in idx.search("Muller")] == ["de1"]
        assert [r.id for r in idx.search("自然言語")] == ["ja1"]

        # Language hint restricts stemmed fields while preserving exact universal field.
        assert idx.search("study", language="de") == []
        assert [r.id for r in idx.search("study", language="en")] == ["en1"]
        assert "<b>studies</b>" in idx.highlight("study")[0].highlight
        assert "<b>Forschungen</b>" in idx.highlight("Forschung")[0].highlight

    # Read-only open auto-loads saved languages config and registers all stemmers.
    with Index.open(db_path, readonly=True) as reader:
        assert [r.id for r in reader.search("Forschung")] == ["de1"]
        assert [r.id for r in reader.search("study")] == ["en1"]
        assert [r.id for r in reader.search("自然言語")] == ["ja1"]

    # Reopening without repeating languages= loads saved config; deleting sidecar rebuilds with lang_field.
    shutil.rmtree(tmp_path / "library.db.dowse")
    with Index.open(db_path) as idx:
        assert [r.id for r in idx.search("Forschung")] == ["de1"]
        assert [r.id for r in idx.search("study")] == ["en1"]
        assert [r.id for r in idx.search("computacao")] == ["pt1"]

    # Switching an existing DB to a single language auto-rebuilds the sidecar.
    with Index.open(db_path, language="english") as idx:
        assert [r.id for r in idx.search("study")] == ["en1"]
        assert idx.search("Forschung") == []

    # Single-language Tamil uses Indic-safe word tokenization before stemming; languages="all" enables all 18.
    with Index.open(tmp_path / "ta.db", language="ta") as idx:
        idx.index_documents([{"id": "t1", "text": "இயற்கை மொழி செயலாக்கம்"}])
        assert [r.id for r in idx.search("மொழி")] == ["t1"]
    with Index.open(":memory:", languages="all") as idx:
        idx.index_documents([{"id": "d1", "text": "Forschungen", "lang": "de"}])
        assert [r.id for r in idx.search("Forschung")] == ["d1"]

    with pytest.raises(ValueError, match="Unsupported language"):
        Index.open(tmp_path / "bad.db", language="klingon")
    with pytest.raises(ValueError, match="not both"):
        Index.open(tmp_path / "bad2.db", language="en", languages=("de",))
    with pytest.raises(ValueError, match="languages must not be empty"):
        Index.open(tmp_path / "bad3.db", languages=())


def test_custom_text_analyzer_and_python_callable_tokenizer(tmp_path):
    # 1. Pure-Rust tantivy.TextAnalyzer with German compound splitting
    compound_analyzer = (
        tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.simple())
        .filter(tantivy.Filter.ascii_fold())
        .filter(tantivy.Filter.lowercase())
        .filter(tantivy.Filter.split_compound(["quanten", "mechanik"]))
        .build()
    )
    db_rust = tmp_path / "compound.db"
    with Index.open(db_rust, tokenizer=compound_analyzer) as idx:
        idx.index_documents([{"id": "d1", "text": "Quantenmechanik Einführung"}])
        assert [r.id for r in idx.search("mechanik")] == ["d1"]
        assert [r.id for r in idx.search("quanten")] == ["d1"]

    with pytest.raises(ValueError, match="custom tokenizer"):
        Index.open(db_rust, readonly=True)
    with Index.open(db_rust, readonly=True, tokenizer=compound_analyzer) as reader:
        assert [r.id for r in reader.search("mechanik")] == ["d1"]

    # 2. Python callable tokenizer (PreTokenizedString path)
    def simple_segmenter(text: str):
        return [tok.lower() for tok in text.replace("-", " ").split() if tok]

    db_py = tmp_path / "pytok.db"
    with Index.open(db_py, tokenizer=simple_segmenter) as idx:
        idx.index_documents(
            [
                {"id": "p1", "text": "CRISPR-Cas9 genome editing paper"},
                {"id": "p2", "text": "Quantum optics review"},
            ]
        )
        assert [r.id for r in idx.search("cas9")] == ["p1"]
        assert [r.id for r in idx.search("genom", prefix=True)] == ["p1"]
        assert [r.id for r in idx.search("editng", fuzzy=True)] == ["p1"]
        hl = idx.highlight("Cas9")[0]
        assert "<b>Cas9</b>" in hl.highlight
        snip = idx.snippet("genome", max_tokens=4)[0]
        assert "<b>genome</b>" in snip.snippet

    with pytest.raises(ValueError, match="custom tokenizer"):
        Index.open(db_py)
    with Index.open(db_py, tokenizer=simple_segmenter) as idx:
        assert [r.id for r in idx.search("cas9")] == ["p1"]
    with Index.open(db_py, readonly=True, tokenizer=simple_segmenter) as reader:
        assert [r.id for r in reader.search("cas9")] == ["p1"]
    # Explicitly switching to built-in multilingual rebuilds cleanly.
    with Index.open(db_py, language="multilingual") as idx:
        assert [r.id for r in idx.search("CRISPR")] == ["p1"]

    # Tuple (token, byte_start, byte_end) return form works with exact byte-offset highlights.
    def tuple_tokenizer(text: str):
        raw = text.encode("utf-8")
        needle = "café".encode()
        pos = raw.find(needle)
        return [("cafe", pos, pos + len(needle))] if pos != -1 else [(text.lower(), 0, len(raw))]

    with Index.open(":memory:", tokenizer=tuple_tokenizer) as idx:
        idx.index_documents([{"id": "t1", "text": "Visit café Paris"}])
        assert "<b>café</b>" in idx.highlight("cafe")[0].highlight


def test_fuzzy_and_prefix_across_search_batch_hybrid_readonly_and_cli(tmp_path, capsys):
    db_path = tmp_path / "fuzzy.db"
    docs = [
        {
            "id": "de",
            "text": "Schrödinger über Quantenmechanik von Müller",
            "emb": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "id": "en",
            "text": "Neural networks for quantum computing arXiv:2303.08774v2",
            "emb": [0.0, 1.0, 0.0, 0.0],
        },
        {"id": "zh", "text": "黑猫警长的故事", "emb": [0.0, 0.0, 1.0, 0.0]},
    ]
    queries = [
        {"id": "q_typo", "text": "Schroedinger", "emb": [1.0, 0.0, 0.0, 0.0]},
        {"id": "q_pref", "text": "quant", "emb": [0.0, 1.0, 0.0, 0.0]},
    ]
    with Index.open(db_path) as idx:
        idx.index_documents(docs)
        idx.index_queries(queries)

        # Exact vs fuzzy vs prefix vs combined fuzzy+prefix
        assert idx.search("Schroedinger") == []
        assert [r.id for r in idx.search("Schroedinger", fuzzy=True)] == ["de"]
        assert [r.id for r in idx.search("Schroedinger", fuzzy=1)] == ["de"]
        assert [r.id for r in idx.search("Schrodingar", fuzzy=2)] == ["de"]
        assert {r.id for r in idx.search("quant", prefix=True)} == {"de", "en"}
        assert [r.id for r in idx.search("08774", prefix=True)] == ["en"]
        assert [r.id for r in idx.search("netwrok", fuzzy=1, prefix=True)] == ["en"]

        # Hybrid search uses fuzzy/prefix on its lexical branch.
        hyb = idx.search(
            "Schroedinger", mode="hybrid", query_embedding=[1.0, 0.0, 0.0, 0.0], fuzzy=True
        )
        assert hyb[0].id == "de"
        assert hyb[0].lexical_rank == 1

        # Fuzzy does not cause CJK single-char blowup.
        assert [r.id for r in idx.search("猫", fuzzy=True)] == ["zh"]

        # batch_search honors fuzzy and prefix.
        run_exact = idx.batch_search("q_typo", mode="lexical")
        assert run_exact["q_typo"] == []
        run_fuzzy = idx.batch_search("q_typo", mode="lexical", fuzzy=True)
        assert [r.id for r in run_fuzzy["q_typo"]] == ["de"]
        run_pref = idx.batch_search("q_pref", mode="lexical", prefix=True)
        assert {r.id for r in run_pref["q_pref"]} == {"de", "en"}

        # Input validation
        for bad in (3, -1, "yes"):
            with pytest.raises(ValueError, match="fuzzy"):
                idx.search("quant", top_k=0, fuzzy=bad)
        with pytest.raises(ValueError, match="prefix"):
            idx.search("quant", top_k=0, prefix=1)  # type: ignore[arg-type]

    with Index.open(db_path, readonly=True) as reader:
        assert [r.id for r in reader.search("Schroedinger", fuzzy=True)] == ["de"]
        assert {r.id for r in reader.search("quant", prefix=True)} == {"de", "en"}

    # CLI wiring: --languages, --lang-field, --fuzzy, --prefix, --cache-dir
    jsonl_path = tmp_path / "cli_docs.jsonl"
    jsonl_path.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in [
                {"id": "c1", "text": "Forschungen über Quantenmechanik", "language": "de"},
                {"id": "c2", "text": "Neural networks", "language": "en"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cli_db = tmp_path / "cli.db"
    cli_cache = tmp_path / "cli_cache"
    assert (
        cli_main(
            [
                "index",
                "--db",
                str(cli_db),
                "--cache-dir",
                str(cli_cache),
                "--languages",
                "en,de",
                "--lang-field",
                "language",
                "--documents",
                str(jsonl_path),
            ]
        )
        == 0
    )
    assert (cli_cache / "tantivy").is_dir()
    assert not (tmp_path / "cli.db.dowse").exists()
    capsys.readouterr()
    assert (
        cli_main(["search", "--db", str(cli_db), "--cache-dir", str(cli_cache), "Forschung"]) == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert [row["id"] for row in out] == ["c1"]
    assert (
        cli_main(
            [
                "search",
                "--db",
                str(cli_db),
                "--cache-dir",
                str(cli_cache),
                "--fuzzy",
                "1",
                "--prefix",
                "netwrok",
            ]
        )
        == 0
    )
    out2 = json.loads(capsys.readouterr().out)
    assert [row["id"] for row in out2] == ["c2"]


def test_legacy_db_without_lang_field_or_lexical_config_upgrades_cleanly(tmp_path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE documents (rowid INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, payload TEXT NOT NULL, text_field TEXT NOT NULL DEFAULT 'text')"
    )
    conn.execute("CREATE TABLE dowse_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute("INSERT INTO dowse_meta VALUES ('lexical_version', '1')")
    conn.execute(
        "INSERT INTO documents (id, payload, text_field) VALUES (?, ?, ?)",
        ("leg1", json.dumps({"id": "leg1", "text": "Schrödinger café 自然语言"}), "text"),
    )
    conn.commit()
    conn.close()

    with Index.open(db_path) as idx:
        assert [r.id for r in idx.search("Schrodinger cafe")] == ["leg1"]
        assert [r.id for r in idx.search("自然语言")] == ["leg1"]
