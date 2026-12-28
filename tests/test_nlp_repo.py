"""Black-box acceptance, parity, hygiene, and unit tests for estudo-de-NLP."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import nltk
import pytest
from bs4 import BeautifulSoup
from nltk.corpus import gutenberg, stopwords
from nltk.probability import FreqDist
from nltk.sentiment import SentimentIntensityAnalyzer

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analise_literaria import (  # noqa: E402
    DEFAULT_BOOKS,
    analyze_book,
    compare_books,
    compute_sentiment_arc,
    document_features,
    ensure_nltk_resources,
    extract_character_adjectives,
    generate_personality_analysis_local,
    get_concordance_string,
    get_most_common_words,
    plot_lexical_dispersion,
    select_dispersion_terms,
    summarize_vader_scores,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
VENV_JUPYTER = REPO_ROOT / ".venv" / "bin" / "jupyter"


@pytest.fixture(scope="session", autouse=True)
def _nltk_ready() -> None:
    ensure_nltk_resources()


def _load_json(rel_path: str) -> dict:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def _parse_html(rel_path: str) -> BeautifulSoup:
    html_text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    return BeautifulSoup(html_text, "html.parser")


def _extract_inline_script(soup: BeautifulSoup) -> str:
    inline_scripts = [
        tag.string or tag.get_text()
        for tag in soup.find_all("script")
        if not tag.get("src") and (tag.string or tag.get_text()).strip()
    ]
    assert inline_scripts, "Expected at least one inline <script> block"
    return "\n".join(inline_scripts)


def _extract_chart_js_payloads(script_text: str) -> dict:
    """Evaluate Chart.js instantiations in Node to inspect exact data arrays."""
    runner = f"""
const charts = {{}};
class MockCtx {{ constructor(id) {{ this.id = id; }} }}
global.document = {{
    getElementById(id) {{
        return {{ getContext() {{ return new MockCtx(id); }} }};
    }}
}};
global.Chart = function(ctx, config) {{
    charts[ctx.id] = config;
}};
{script_text}
process.stdout.write(JSON.stringify(charts));
"""
    proc = subprocess.run(
        ["node", "-e", runner],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# 1. Unit tests of src/analise_literaria.py
# ---------------------------------------------------------------------------


def test_get_most_common_words_descending_order() -> None:
    tokens = ["whale"] * 5 + ["sea"] * 3 + ["ahab"] * 4 + ["ship"] * 1 + ["crew"] * 2
    fdist = FreqDist(tokens)
    result = get_most_common_words(fdist, n=4)
    assert result == ["whale", "ahab", "sea", "crew"]
    counts = [fdist[w] for w in result]
    assert counts == sorted(counts, reverse=True)


def test_document_features_case_insensitive() -> None:
    doc = ["Captain", "Ahab", "Sailed", "THE", "Sea"]
    features = document_features(doc, ["ahab", "whale", "captain"])
    assert features["contains(ahab)"] is True
    assert features["contains(captain)"] is True
    assert features["contains(whale)"] is False


def test_extract_character_adjectives_strict_alphabetic_gt1() -> None:
    tagged_sents = [
        [
            ("'", "POS"),
            ("s", "JJ"),
            ("t", "JJ"),
            ('"', "JJ"),
            (",", ","),
            ("!--", "JJ"),
            ("Ahab", "NNP"),
            ("was", "VBD"),
            ("wild", "JJ"),
            ("and", "CC"),
            ("old", "JJ"),
            ("!", "."),
        ]
    ]
    adjs = extract_character_adjectives(tagged_sents, ["Ahab"], top_n=10)["Ahab"]
    words = [w for w, _ in adjs]
    assert set(words) == {"wild", "old"}
    for w in words:
        assert w.isalpha() and len(w) > 1


@pytest.mark.parametrize(
    ("char_name", "adjectives"),
    [
        ("Hatter", [("first", 3), ("wide", 2), ("slightest", 1), ("mournful", 1), ("clean", 1)]),
        ("Observer", []),
        ("Ahab", [("old", 19), ("wild", 5)]),
        ("Queequeg", [("poor", 12), ("good", 4), ("great", 6), ("little", 2)]),
    ],
)
def test_generate_personality_analysis_local_well_formed(
    char_name: str,
    adjectives: list[tuple[str, int]],
) -> None:
    prose = generate_personality_analysis_local(char_name, adjectives, "Alice no País das Maravilhas")
    assert prose.strip()
    assert "figura A recorrência" not in prose
    assert ".." not in prose
    assert ".," not in prose
    assert ",." not in prose
    assert prose.endswith(".")


def test_get_concordance_string_restores_stdout_on_exception() -> None:
    class FailingText:
        def concordance(self, word: str, lines: int = 5) -> None:
            print("partial output before error")
            raise RuntimeError("boom")

    sentinel_stdout = sys.stdout
    with pytest.raises(RuntimeError, match="boom"):
        get_concordance_string(FailingText(), "whale")  # type: ignore[arg-type]
    assert sys.stdout is sentinel_stdout


def test_plot_lexical_dispersion_austen_sense_marianne_and_terms(tmp_path: Path) -> None:
    words = list(gutenberg.words("austen-sense.txt"))
    stop_words = set(stopwords.words("english"))
    alpha_content = [w.lower() for w in words if w.isalpha() and w.lower() not in stop_words]
    fdist = FreqDist(alpha_content)

    chars = ["Elinor", "Marianne", "Willoughby", "Edward", "Brandon"]
    terms = select_dispersion_terms(fdist, chars, n_theme=5)

    assert len(terms) == 10
    assert terms[:5] == chars
    char_lower = {c.lower() for c in chars}
    theme_terms = terms[5:]
    assert len(theme_terms) == 5
    assert all(t.lower() not in char_lower for t in theme_terms)

    marianne_count = sum(1 for w in words if w.lower() == "marianne")
    assert marianne_count > 0

    out_png = tmp_path / "dispersao_austen_test.png"
    returned = plot_lexical_dispersion(words, terms, "Razão e Sensibilidade", out_png)
    assert returned == out_png
    assert out_png.exists()
    data = out_png.read_bytes()
    assert data.startswith(PNG_MAGIC)
    assert len(data) > 5000


def test_vader_sentiment_helpers_and_analyze_book_and_compare(tmp_path: Path) -> None:
    sia = SentimentIntensityAnalyzer()
    sample_sents = [
        ["This", "is", "a", "wonderful", "and", "happy", "voyage"],
        ["The", "ship", "sailed", "across", "the", "water"],
        ["Terrible", "storm", "and", "dreadful", "tragedy", "destroyed", "hope"],
    ] * 10
    summary = summarize_vader_scores(sample_sents, sia)
    assert -1.0 <= summary["mean_compound"] <= 1.0
    assert 99.9 <= (summary["pos_pct"] + summary["neu_pct"] + summary["neg_pct"]) <= 100.1

    arc = compute_sentiment_arc(sample_sents, sia, windows=20)
    assert len(arc) == 20
    assert all(-1.0 <= w["mean_compound"] <= 1.0 for w in arc)

    alice_res = analyze_book(
        "carroll-alice.txt",
        ["Alice", "Hatter", "Queen", "Rabbit", "Dormouse"],
        "Alice no País das Maravilhas",
        output_dir=tmp_path,
        sia=sia,
        write_files=True,
    )
    for sent_key in ("overall_sentiment", "ending_sentiment"):
        s = alice_res[sent_key]
        assert -1.0 <= s["mean_compound"] <= 1.0
        assert 99.9 <= (s["pos_pct"] + s["neu_pct"] + s["neg_pct"]) <= 100.1

    assert len(alice_res["sentiment_arc"]) == 20
    assert (tmp_path / "dispersao_carroll-alice_txt.png").read_bytes().startswith(PNG_MAGIC)
    assert (tmp_path / "arco_sentimento_carroll-alice_txt.png").read_bytes().startswith(PNG_MAGIC)

    comp = compare_books([alice_res], output_dir=tmp_path, write_files=True)
    assert len(comp["books"]) == 1
    assert (tmp_path / "comparativo_livros.png").read_bytes().startswith(PNG_MAGIC)
    assert (tmp_path / "reports" / "comparativo_livros.json").exists()

    comp_json = _load_json("reports/comparativo_livros.json")
    assert len(comp_json["books"]) == 3
    for b in comp_json["books"]:
        assert 99.9 <= (b["pos_pct"] + b["neu_pct"] + b["neg_pct"]) <= 100.1
        assert -1.0 <= b["mean_compound"] <= 1.0
        assert b["unique_vocab"] > 0
        assert 0.0 < b["ttr"] < 1.0
        assert b["mean_sentence_length"] > 0
        assert b["character_mention_density_per_1k"] > 0


# ---------------------------------------------------------------------------
# 2. Parity & artifact integrity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "md_filename",
    [
        "analise_melville-moby_dick_txt.md",
        "analise_austen-sense_txt.md",
        "analise_carroll-alice_txt.md",
    ],
)
def test_markdown_reports_clean_and_nonempty(md_filename: str) -> None:
    md_path = REPO_ROOT / md_filename
    assert md_path.exists()
    content = md_path.read_text(encoding="utf-8")
    assert len(content.strip()) > 500
    assert "figura A recorrência" not in content

    # Extract every adjective list printed as "tais como *adj1, adj2, ...*"
    adj_matches = re.findall(r"tais como \*([^*]+)\*", content)
    assert adj_matches, f"Expected adjective lists in {md_filename}"
    for raw_list in adj_matches:
        tokens = [t.strip() for t in raw_list.split(",") if t.strip()]
        assert tokens, f"Empty adjective list in {md_filename}"
        for tok in tokens:
            assert tok.isalpha() and len(tok) > 1, f"Invalid adjective token {tok!r} in {md_filename}"


@pytest.mark.parametrize(
    "png_filename",
    [
        "dispersao_melville-moby_dick_txt.png",
        "dispersao_austen-sense_txt.png",
        "dispersao_carroll-alice_txt.png",
        "arco_sentimento_melville-moby_dick_txt.png",
        "arco_sentimento_austen-sense_txt.png",
        "arco_sentimento_carroll-alice_txt.png",
        "comparativo_livros.png",
    ],
)
def test_png_artifacts_exist_and_valid(png_filename: str) -> None:
    png_path = REPO_ROOT / png_filename
    assert png_path.exists(), f"Missing {png_filename}"
    raw = png_path.read_bytes()
    assert raw.startswith(PNG_MAGIC)
    assert len(raw) > 5000


def test_full_parity_between_json_markdown_and_html() -> None:
    moby = _load_json("reports/moby_dick_summary.json")
    comp = _load_json("reports/comparativo_livros.json")
    moby_md = (REPO_ROOT / "analise_melville-moby_dick_txt.md").read_text(encoding="utf-8")

    # Verify Markdown vs moby_dick_summary.json parity
    md_terms = re.findall(r"^\d+\.\s+\*\*([a-zA-Z]+)\*\*\s+\((\d+)\s+ocorrências\):", moby_md, flags=re.M)
    assert [(t, int(c)) for t, c in md_terms] == [(x["term"], x["count"]) for x in moby["top_terms"]]

    ov = moby["overall_sentiment"]
    assert f"**{ov['label']}** (Compound médio: {ov['mean_compound']:+.4f} | Pos: {ov['pos_pct']:.2f}%, Neu: {ov['neu_pct']:.2f}%, Neg: {ov['neg_pct']:.2f}%)" in moby_md

    en = moby["ending_sentiment"]
    assert f"**{en['label']}** (Compound médio: {en['mean_compound']:+.4f} | Pos: {en['pos_pct']:.2f}%, Neu: {en['neu_pct']:.2f}%, Neg: {en['neg_pct']:.2f}%)" in moby_md

    for char, cs in moby["character_sentiment"].items():
        assert (
            f"**{char}** ({cs['sentence_count']} sentenças): **{cs['label']}** "
            f"(Compound médio: {cs['mean_compound']:+.4f} | Pos: {cs['pos_pct']:.2f}%, "
            f"Neu: {cs['neu_pct']:.2f}%, Neg: {cs['neg_pct']:.2f}%)."
        ) in moby_md

    for char, adj_items in moby["character_adjectives"].items():
        expected_adj_str = ", ".join(item["adjective"] for item in adj_items)
        assert f"'{char}' em 'Moby Dick' — tais como *{expected_adj_str}*" in moby_md

    # Verify BOTH resumo.html and docs/index.html against JSONs
    for html_rel in ("resumo.html", "docs/index.html"):
        soup = _parse_html(html_rel)
        script_text = _extract_inline_script(soup)
        charts = _extract_chart_js_payloads(script_text)

        # 1) Top 10 terms & counts (OL + Chart.js)
        ol_items = [li.get_text(" ", strip=True) for li in soup.select("#frequencia ol li")]
        expected_ol = [f"{item['term']} — {item['count']} ocorrências" for item in moby["top_terms"]]
        assert ol_items == expected_ol
        assert charts["termFrequencyChart"]["data"]["labels"] == [x["term"] for x in moby["top_terms"]]
        assert charts["termFrequencyChart"]["data"]["datasets"][0]["data"] == [x["count"] for x in moby["top_terms"]]

        # 2) 6-bin lexical dispersion
        bins = moby["lexical_dispersion_bins"]
        disp_data = charts["lexicalDispersionChart"]["data"]
        assert disp_data["labels"] == bins["labels"]
        disp_series = {ds["label"]: ds["data"] for ds in disp_data["datasets"]}
        assert disp_series == bins["series"]

        # 3) Overall VADER Pos/Neu/Neg
        ov_chart = charts["overallSentimentChart"]["data"]
        assert ov_chart["labels"] == ["Positivo", "Neutro", "Negativo"]
        assert ov_chart["datasets"][0]["data"] == [ov["pos_pct"], ov["neu_pct"], ov["neg_pct"]]

        # 4) Ending 10% VADER Pos/Neu/Neg
        en_chart = charts["endingSentimentChart"]["data"]
        assert en_chart["labels"] == ["Positivo", "Neutro", "Negativo"]
        assert en_chart["datasets"][0]["data"] == [en["pos_pct"], en["neu_pct"], en["neg_pct"]]

        # 5) Character sentiment radar (Ahab, Ishmael, Starbuck) + 5-character HTML table
        radar = charts["characterSentimentChart"]["data"]
        assert radar["labels"] == ["Positivo (%)", "Neutro (%)", "Negativo (%)"]
        radar_by_char = {ds["label"]: ds["data"] for ds in radar["datasets"]}
        for char in ("Ahab", "Ishmael", "Starbuck"):
            cs = moby["character_sentiment"][char]
            assert radar_by_char[char] == [cs["pos_pct"], cs["neu_pct"], cs["neg_pct"]]

        char_rows = soup.select("#sentimento table tbody tr")
        assert len(char_rows) == 5
        for row in char_rows:
            cols = [td.get_text(strip=True) for td in row.find_all("td")]
            char_name = cols[0]
            cs = moby["character_sentiment"][char_name]
            assert cols[1] == str(cs["sentence_count"])
            assert cols[2] == f"{cs['pos_pct']:.2f}%"
            assert cols[3] == f"{cs['neu_pct']:.2f}%"
            assert cols[4] == f"{cs['neg_pct']:.2f}%"
            assert cols[5] == f"{cs['mean_compound']:+.4f}"
            assert cols[6] == cs["label"]

        # 6) Ahab & Ishmael adjective bubble charts
        for chart_id, char in (("ahabPersonalityChart", "Ahab"), ("ishmaelPersonalityChart", "Ishmael")):
            ds_list = charts[chart_id]["data"]["datasets"]
            got_adjs = [(ds["label"], ds["data"][0]["count"]) for ds in ds_list]
            expected_adjs = [(a["adjective"], a["count"]) for a in moby["character_adjectives"][char]]
            assert got_adjs == expected_adjs

        # 7) P3-A 20-window sentiment arc
        arc_chart = charts["sentimentArcChart"]["data"]
        assert arc_chart["labels"] == [w["label"] for w in moby["sentiment_arc"]]
        assert arc_chart["datasets"][0]["data"] == [w["mean_compound"] for w in moby["sentiment_arc"]]

        # 8) P3-B 3-book comparison (Chart.js + HTML table)
        comp_chart = charts["booksComparisonChart"]["data"]
        assert comp_chart["labels"] == [b["book_title"] for b in comp["books"]]
        comp_ds = {ds["label"]: ds["data"] for ds in comp_chart["datasets"]}
        assert comp_ds["Positivo (%)"] == [b["pos_pct"] for b in comp["books"]]
        assert comp_ds["Neutro (%)"] == [b["neu_pct"] for b in comp["books"]]
        assert comp_ds["Negativo (%)"] == [b["neg_pct"] for b in comp["books"]]

        comp_rows = soup.select("#comparativo table tbody tr")
        assert len(comp_rows) == 3
        for row, book in zip(comp_rows, comp["books"]):
            cols = [td.get_text(strip=True) for td in row.find_all("td")]
            assert cols[0] == book["book_title"]
            assert cols[1] == f"{book['total_tokens']:,}"
            assert cols[2] == f"{book['unique_vocab']:,}"
            assert cols[3] == f"{book['ttr'] * 100:.2f}%"
            assert cols[4] == f"{book['mean_sentence_length']:.2f}"
            assert cols[5] == f"{book['pos_pct']:.2f}%"
            assert cols[6] == f"{book['neu_pct']:.2f}%"
            assert cols[7] == f"{book['neg_pct']:.2f}%"
            assert cols[8] == f"{book['mean_compound']:+.4f}"
            assert cols[9] == f"{book['character_mention_density_per_1k']:.2f}/1k"


# ---------------------------------------------------------------------------
# 3. HTML/JS & GitHub Pages hygiene
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("html_rel", ["resumo.html", "docs/index.html"])
def test_html_js_syntax_bubble_labels_and_tooltip_guard(html_rel: str, tmp_path: Path) -> None:
    soup = _parse_html(html_rel)
    script_text = _extract_inline_script(soup)

    js_file = tmp_path / f"{Path(html_rel).stem}.js"
    js_file.write_text(script_text, encoding="utf-8")
    proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
    assert proc.returncode == 0, f"node --check failed for {html_rel}: {proc.stderr}"

    assert "bubbleLabelsPlugin" in script_text
    assert "plugins: [bubbleLabelsPlugin]" in script_text
    assert "legend: { display: true" in script_text
    assert "!item.chart.data.labels" in script_text


def test_github_pages_docs_no_parent_traversal_and_assets_exist() -> None:
    docs_dir = REPO_ROOT / "docs"
    soup = _parse_html("docs/index.html")
    raw_html = (docs_dir / "index.html").read_text(encoding="utf-8")
    assert "../" not in raw_html

    local_refs: list[str] = []
    for tag in soup.find_all(["img", "script", "link", "a"]):
        for attr in ("src", "href"):
            val = tag.get(attr)
            if not val or val.startswith(("http://", "https://", "#", "mailto:")):
                continue
            assert not val.startswith("/"), f"Unexpected root-absolute path {val!r} in docs/index.html"
            assert ".." not in Path(val).parts, f"Parent traversal in docs/index.html: {val!r}"
            local_refs.append(val)

    assert local_refs, "Expected local ./assets/... references in docs/index.html"
    for ref in local_refs:
        assert ref.startswith("./assets/"), f"Expected ./assets/ path, got {ref!r}"
        resolved = (docs_dir / ref).resolve()
        assert resolved.is_relative_to(docs_dir.resolve())
        assert resolved.exists(), f"Missing GitHub Pages asset: {ref}"
        assert resolved.read_bytes().startswith(PNG_MAGIC)


# ---------------------------------------------------------------------------
# 4. Repo hygiene & safe notebook execution
# ---------------------------------------------------------------------------


def test_repo_hygiene_files_and_clean_sources() -> None:
    entries = {p.name for p in REPO_ROOT.iterdir()}
    assert "README.md" in entries
    assert "readme.md" not in entries
    for required in ("requirements.txt", ".gitignore", "LICENSE"):
        assert (REPO_ROOT / required).is_file(), f"Missing {required}"
    assert (REPO_ROOT / "docs" / "index.html").is_file()

    assert list(REPO_ROOT.rglob("*.ipynb.txt")) == []

    nb_text = (REPO_ROOT / "analise_literaria.ipynb").read_text(encoding="utf-8")
    assert r"C:\Users\mmaur" not in nb_text
    assert "C:\\\\Users\\\\mmaur" not in nb_text

    src_text = (REPO_ROOT / "src" / "analise_literaria.py").read_text(encoding="utf-8")
    assert "movie_reviews" not in src_text
    assert "MultinomialNB" not in src_text


def test_notebook_executes_cleanly_via_nbconvert(tmp_path: Path) -> None:
    nb_path = REPO_ROOT / "analise_literaria.ipynb"
    assert VENV_JUPYTER.is_file(), f"Missing {VENV_JUPYTER}"

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    proc = subprocess.run(
        [
            str(VENV_JUPYTER),
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--ExecutePreprocessor.timeout=300",
            "--output-dir",
            str(tmp_path),
            str(nb_path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"nbconvert failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    executed_nb = tmp_path / "analise_literaria.ipynb"
    assert executed_nb.is_file()
    nb_data = json.loads(executed_nb.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb_data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        errors = [out for out in cell.get("outputs", []) if out.get("output_type") == "error"]
        assert not errors, f"Cell {idx} raised error: {errors}"
