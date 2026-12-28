"""Pipeline modular de análise literária computacional com NLTK e VADER."""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import nltk
from nltk.corpus import gutenberg, stopwords
from nltk.probability import FreqDist
from nltk.sentiment import SentimentIntensityAnalyzer


CORE_NLTK_RESOURCES: list[tuple[str, str]] = [
    ("corpora/gutenberg", "gutenberg"),
    ("corpora/stopwords", "stopwords"),
    ("sentiment/vader_lexicon", "vader_lexicon"),
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
]

DEFAULT_BOOKS: list[tuple[str, list[str], str]] = [
    ("melville-moby_dick.txt", ["Ahab", "Queequeg", "Starbuck", "Ishmael", "Stubb"], "Moby Dick"),
    ("austen-sense.txt", ["Elinor", "Marianne", "Willoughby", "Edward", "Brandon"], "Razão e Sensibilidade"),
    ("carroll-alice.txt", ["Alice", "Hatter", "Queen", "Rabbit", "Dormouse"], "Alice no País das Maravilhas"),
]


def ensure_nltk_resources(extra_resources: Sequence[tuple[str, str]] | None = None) -> None:
    """Garante o download seguro dos corpora e modelos NLTK necessários."""
    resources = list(CORE_NLTK_RESOURCES)
    if extra_resources:
        resources.extend(extra_resources)

    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


def get_most_common_words(freq_dist: FreqDist, n: int = 2000) -> list[str]:
    """Retorna as n palavras mais frequentes em ordem decrescente."""
    return [w for w, _ in freq_dist.most_common(n)]


def document_features(document: Iterable[str], word_features: Sequence[str]) -> dict[str, bool]:
    """Extrai features booleanas case-insensitive de presença de palavras."""
    document_words = {w.lower() for w in document}
    return {f"contains({word})": (word.lower() in document_words) for word in word_features}


def get_concordance_string(text_obj: nltk.Text, word: str, lines: int = 5) -> str:
    """Captura a saída de concordância do NLTK garantindo restauração de sys.stdout."""
    old_stdout = sys.stdout
    captured_output = io.StringIO()
    try:
        sys.stdout = captured_output
        text_obj.concordance(word, lines=lines)
    finally:
        sys.stdout = old_stdout

    output = captured_output.getvalue().strip()
    if output.startswith("Displaying"):
        parts = output.split("\n", 1)
        match_info = parts[0]
        matches = re.findall(r"\d+", match_info)
        if len(matches) >= 2 and len(parts) == 2:
            header = f"Exibindo {matches[0]} de {matches[1]} ocorrências:\n"
            output = header + parts[1]
    return output


def extract_character_adjectives(
    tagged_sentences: Sequence[Sequence[tuple[str, str]]] | Sequence[tuple[str, str]],
    char_names: Sequence[str],
    top_n: int = 5,
) -> dict[str, list[tuple[str, int]]]:
    """Extrai os top_n adjetivos alfabéticos próximos a cada personagem."""
    if not tagged_sentences:
        return {char: [] for char in char_names}

    # Aceita tanto lista de sentenças etiquetadas quanto lista plana de tuplas (palavra, tag).
    first = tagged_sentences[0]
    if isinstance(first, tuple) and len(first) == 2 and isinstance(first[0], str):
        sentences_iter: Sequence[Sequence[tuple[str, str]]] = [tagged_sentences]  # type: ignore[list-item]
    else:
        sentences_iter = tagged_sentences  # type: ignore[assignment]

    char_map = {char.lower(): char for char in char_names}
    char_adjs: dict[str, list[str]] = {char: [] for char in char_names}

    for sent in sentences_iter:
        sent_len = len(sent)
        for i, (word, _tag) in enumerate(sent):
            canonical = char_map.get(word.lower())
            if canonical is None:
                continue
            start = max(0, i - 5)
            end = min(sent_len, i + 6)
            for j in range(start, end):
                if j == i:
                    continue
                adj_word, adj_tag = sent[j]
                if (
                    adj_tag.startswith("JJ")
                    and adj_word.isalpha()
                    and len(adj_word) > 1
                    and adj_word.lower() not in char_map
                ):
                    char_adjs[canonical].append(adj_word.lower())

    return {char: FreqDist(char_adjs[char]).most_common(top_n) for char in char_names}


def _normalize_adjectives(adj_counts: Any) -> list[str]:
    if isinstance(adj_counts, dict):
        items = sorted(adj_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return [str(k) for k, _ in items]
    result: list[str] = []
    for item in adj_counts:
        if isinstance(item, (tuple, list)) and item:
            result.append(str(item[0]))
        else:
            result.append(str(item))
    return result


def generate_personality_analysis_local(
    char_name: str,
    adj_counts: Any,
    book_title: str | None = None,
) -> str:
    """Gera análise textual gramaticalmente íntegra dos traços do personagem."""
    top_adjectives = _normalize_adjectives(adj_counts)
    if not top_adjectives:
        return (
            f"Não foram encontrados adjetivos descritivos suficientes nas proximidades de '{char_name}' "
            "para gerar uma análise de personalidade detalhada. Isso pode indicar que o personagem é mais "
            "um observador ou que sua personalidade é revelada por ações em vez de descrições diretas."
        )

    title_clause = f" em '{book_title}'" if book_title else ""
    intro = (
        f"Com base nos adjetivos mais associados a '{char_name}'{title_clause} — "
        f"tais como *{', '.join(top_adjectives)}* — podemos inferir traços importantes de sua personalidade. "
    )

    adj_set = {a.lower() for a in top_adjectives}
    clauses: list[str] = []
    if adj_set & {"poor", "unhappy", "wretched", "sad", "miserable", "melancholy", "dark", "gloomy"}:
        clauses.append("marcada pelo sofrimento ou pela melancolia")
    if adj_set & {"good", "dear", "kind", "honest", "gentle", "noble", "generous", "sweet", "amiable"}:
        clauses.append("de bom caráter e virtuosa")
    if adj_set & {"little", "young", "small", "innocent", "naive"}:
        clauses.append("jovem, talvez ingênua ou em processo de amadurecimento")
    if adj_set & {"old", "great", "wild", "grand", "fierce", "proud", "mighty", "wise"}:
        clauses.append("imponente, experiente e de grande importância na trama")

    if clauses:
        if len(clauses) == 1:
            joined = clauses[0]
        elif len(clauses) == 2:
            joined = f"{clauses[0]} e {clauses[1]}"
        else:
            joined = f"{', '.join(clauses[:-1])} e {clauses[-1]}"
        middle = (
            "Esses termos sugerem que o personagem é percebido pelo narrador e por outros personagens "
            f"como uma figura {joined}. "
        )
    else:
        middle = (
            "Esses termos sugerem que o personagem é percebido pelo narrador e por outros personagens "
            "com traços singulares e marcantes nos episódios em que participa. "
        )

    outro = "A recorrência desses adjetivos molda a forma como o leitor o vê, construindo sua imagem ao longo da narrativa."
    return intro + middle + outro


def generate_summary_local(sentences: Sequence[Sequence[str]], top_words: Sequence[str], book_title: str) -> str:
    """Gera um resumo extrativo com base nas sentenças mais representativas."""
    top_set = {w.lower() for w in top_words}
    sentence_scores: dict[int, int] = {}
    for i, sent in enumerate(sentences):
        if 5 < len(sent) < 50:
            sent_lower = {w.lower() for w in sent}
            sentence_scores[i] = len(top_set & sent_lower)

    top_indices = sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:3]  # type: ignore[arg-type]
    top_indices.sort()
    summary_sents = [" ".join(sentences[i]) for i in top_indices]

    preamble = (
        f"A análise das palavras-chave mais frequentes de '{book_title}' aponta para um tema central claro. "
        f"As sentenças mais representativas da obra, com base nesses termos, são:\n\n"
        f"> \"...{'...'.join(summary_sents)}...\"\n\n"
        "Isso sugere que o núcleo da narrativa envolve "
    )

    if "sea" in top_set or "whale" in top_set or "ship" in top_set:
        conclusion = "uma jornada marítima épica, possivelmente perigosa e com elementos de caça ou obsessão."
    elif "love" in top_set or "sister" in top_set or "mrs" in top_set:
        conclusion = "as complexidades dos relacionamentos sociais e românticos, focando na vida e nos sentimentos de suas protagonistas femininas."
    elif "alice" in top_set or "queen" in top_set or "rabbit" in top_set:
        conclusion = "uma aventura fantástica e ilógica, explorando temas de identidade e o absurdo através de diálogos com criaturas surreais."
    else:
        conclusion = "os temas destacados pelas palavras-chave principais."

    return preamble + conclusion


def classify_vader_compound(compound: float) -> str:
    """Classifica um score compound VADER nos limiares canônicos."""
    if compound >= 0.05:
        return "Positivo"
    if compound <= -0.05:
        return "Negativo"
    return "Neutro"


def summarize_vader_scores(
    sentences: Sequence[Sequence[str]],
    sia: SentimentIntensityAnalyzer,
) -> dict[str, Any]:
    """Calcula percentuais Positivo/Neutro/Negativo e compound médio com VADER."""
    total = len(sentences)
    if total == 0:
        return {
            "pos_pct": 0.0,
            "neu_pct": 0.0,
            "neg_pct": 0.0,
            "mean_compound": 0.0,
            "sentence_count": 0,
            "label": "Neutro",
        }

    pos = 0
    neu = 0
    neg = 0
    compound_sum = 0.0
    for sent in sentences:
        compound = sia.polarity_scores(" ".join(sent))["compound"]
        compound_sum += compound
        sentiment = classify_vader_compound(compound)
        if sentiment == "Positivo":
            pos += 1
        elif sentiment == "Negativo":
            neg += 1
        else:
            neu += 1

    mean_compound = round(compound_sum / total, 4)
    return {
        "pos_pct": round(100.0 * pos / total, 2),
        "neu_pct": round(100.0 * neu / total, 2),
        "neg_pct": round(100.0 * neg / total, 2),
        "mean_compound": mean_compound,
        "sentence_count": total,
        "label": classify_vader_compound(mean_compound),
    }


def compute_sentiment_arc(
    sentences: Sequence[Sequence[str]],
    sia: SentimentIntensityAnalyzer,
    windows: int = 20,
) -> list[dict[str, Any]]:
    """Calcula o arco de sentimento VADER em janelas percentuais ao longo do livro."""
    total = len(sentences)
    if total == 0:
        return []

    arc: list[dict[str, Any]] = []
    step_pct = 100 // windows
    for idx in range(windows):
        start = int(idx * total / windows)
        end = int((idx + 1) * total / windows)
        chunk = sentences[start:end] if end > start else sentences[start : start + 1]
        summary = summarize_vader_scores(chunk, sia)
        arc.append(
            {
                "window": idx + 1,
                "label": f"{idx * step_pct}-{(idx + 1) * step_pct}%",
                "mean_compound": summary["mean_compound"],
                "pos_pct": summary["pos_pct"],
                "neu_pct": summary["neu_pct"],
                "neg_pct": summary["neg_pct"],
                "sentence_count": len(chunk),
            }
        )
    return arc


def select_dispersion_terms(
    fdist_content: FreqDist,
    main_character_names: Sequence[str],
    n_theme: int = 5,
) -> list[str]:
    """Seleciona personagens principais + n_theme palavras temáticas não-personagem."""
    char_set = {c.lower() for c in main_character_names}
    theme_words = [w for w, _ in fdist_content.most_common(20) if w not in char_set][:n_theme]
    return list(main_character_names) + theme_words


def plot_lexical_dispersion(
    words: Sequence[str],
    terms: Sequence[str],
    book_title_pt: str,
    output_path: str | Path,
) -> Path:
    """Gera gráfico de dispersão lexical diretamente com Matplotlib (case-insensitive)."""
    words_lower = [w.lower() for w in words]
    fig, ax = plt.subplots(figsize=(10, 6))

    for y_idx, term in enumerate(terms):
        target = term.lower()
        offsets = [i for i, w in enumerate(words_lower) if w == target]
        if offsets:
            ax.plot(offsets, [y_idx] * len(offsets), "|", color="#118AB2", markersize=10, markeredgewidth=1.1)

    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels(terms, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(1, len(words_lower)))
    ax.set_xlabel("Deslocamento de Palavras (Word Offset)", fontsize=11)
    ax.set_title(f'Distribuição Lexical em "{book_title_pt}"', fontsize=14, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def compute_lexical_dispersion_bins(
    words: Sequence[str],
    terms: Sequence[str],
    num_bins: int = 6,
) -> dict[str, Any]:
    """Conta ocorrências reais de termos em faixas percentuais iguais da obra."""
    words_lower = [w.lower() for w in words]
    total = len(words_lower)
    labels = ["0-17%", "17-33%", "33-50%", "50-67%", "67-83%", "83-100%"] if num_bins == 6 else [
        f"Bin {i + 1}" for i in range(num_bins)
    ]
    series: dict[str, list[int]] = {}
    for term in terms:
        target = term.lower()
        counts: list[int] = []
        for idx in range(num_bins):
            start = int(idx * total / num_bins)
            end = int((idx + 1) * total / num_bins)
            counts.append(sum(1 for w in words_lower[start:end] if w == target))
        series[term] = counts
    return {"labels": labels, "series": series}


def plot_sentiment_arc(
    arc_data: Sequence[dict[str, Any]],
    book_title_pt: str,
    output_path: str | Path,
) -> Path:
    """Plota o arco de sentimento VADER em 20 janelas percentuais da narrativa."""
    x = [item["window"] for item in arc_data]
    y = [item["mean_compound"] for item in arc_data]
    tick_labels = [item["label"] for item in arc_data]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0)
    ax.plot(x, y, color="#073B4C", linewidth=2.2, marker="o", markersize=5)
    ax.fill_between(x, y, 0.0, where=[v >= 0 for v in y], interpolate=True, color="#06D6A0", alpha=0.28)
    ax.fill_between(x, y, 0.0, where=[v < 0 for v in y], interpolate=True, color="#FF6B6B", alpha=0.28)

    step = 2 if len(x) >= 10 else 1
    ax.set_xticks(x[::step])
    ax.set_xticklabels(tick_labels[::step], rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Compound Médio (VADER)", fontsize=10.5)
    ax.set_xlabel("Progresso da Narrativa (% de sentenças)", fontsize=10.5)
    ax.set_title(f'Arco de Sentimento ao Longo de "{book_title_pt}"', fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def analyze_book(
    fileid: str,
    main_character_names: Sequence[str],
    book_title_pt: str,
    output_dir: str | Path = ".",
    sia: SentimentIntensityAnalyzer | None = None,
    write_files: bool = True,
) -> dict[str, Any]:
    """Executa análise completa de um livro do Gutenberg com VADER e Matplotlib."""
    ensure_nltk_resources()
    if sia is None:
        sia = SentimentIntensityAnalyzer()

    out_dir = Path(output_dir)
    slug = fileid.replace(".", "_")

    words = list(gutenberg.words(fileid))
    text = nltk.Text(words)
    sentences = list(gutenberg.sents(fileid))
    stop_words = set(stopwords.words("english"))

    alpha_words = [w.lower() for w in words if w.isalpha()]
    content_words = [w for w in alpha_words if w not in stop_words]
    fdist_content = FreqDist(content_words)

    top_15_words = [w for w, _ in fdist_content.most_common(15)]
    top_10_terms = [{"term": w, "count": int(c)} for w, c in fdist_content.most_common(10)]
    summary_text = generate_summary_local(sentences, top_15_words, book_title_pt)

    concordances = [
        {"term": item["term"], "count": item["count"], "concordance": get_concordance_string(text, item["term"], lines=5)}
        for item in top_10_terms
    ]

    overall_sentiment = summarize_vader_scores(sentences, sia)
    final_start = int(len(sentences) * 0.9)
    ending_sentiment = summarize_vader_scores(sentences[final_start:], sia)

    character_sentiment: dict[str, dict[str, Any]] = {}
    for char in main_character_names:
        target = char.lower()
        char_sents = [s for s in sentences if any(w.lower() == target for w in s)]
        character_sentiment[char] = summarize_vader_scores(char_sents, sia)

    sentiment_arc = compute_sentiment_arc(sentences, sia, windows=20)
    plot_words = select_dispersion_terms(fdist_content, main_character_names, n_theme=5)

    dispersion_filename = f"dispersao_{slug}.png"
    arc_filename = f"arco_sentimento_{slug}.png"
    if write_files:
        plot_lexical_dispersion(words, plot_words, book_title_pt, out_dir / dispersion_filename)
        plot_sentiment_arc(sentiment_arc, book_title_pt, out_dir / arc_filename)

    tagged_sentences = nltk.pos_tag_sents(sentences)
    char_adjectives = extract_character_adjectives(tagged_sentences, main_character_names, top_n=5)
    personality_profiles = {
        char: generate_personality_analysis_local(char, char_adjectives[char], book_title_pt)
        for char in main_character_names
    }

    words_lower = [w.lower() for w in words]
    char_counts = {char: words_lower.count(char.lower()) for char in main_character_names}
    unique_vocab = len(set(alpha_words))
    alpha_count = len(alpha_words)
    total_tokens = len(words)
    sentence_count = len(sentences)
    ttr = round(unique_vocab / alpha_count, 4) if alpha_count else 0.0
    mean_sent_len = round(total_tokens / sentence_count, 2) if sentence_count else 0.0
    total_char_mentions = sum(char_counts.values())
    char_density = round(1000.0 * total_char_mentions / alpha_count, 2) if alpha_count else 0.0

    report_lines = [
        f"# Raio-X do Livro: {book_title_pt}",
        "",
        (
            f'Este documento apresenta uma análise computacional do romance "{book_title_pt}", '
            "extraindo insights sobre tema, léxico, estrutura emocional (VADER) e caracterização de personagens."
        ),
        "",
        "### 1. Resumo do Tema Central",
        "",
        summary_text,
        "",
        "### 2. Os Dez Termos Mais Usados e Seus Contextos",
        "",
        "Aqui estão os termos de conteúdo mais recorrentes e como eles são tipicamente utilizados na obra:",
        "",
    ]
    for idx, item in enumerate(concordances, start=1):
        report_lines.extend(
            [
                f"{idx}. **{item['term']}** ({item['count']} ocorrências):",
                "```",
                item["concordance"],
                "```",
            ]
        )

    report_lines.extend(
        [
            "### 3. Análise de Sentimento (VADER)",
            "",
            (
                f"* **Sentimento Geral do Livro**: **{overall_sentiment['label']}** "
                f"(Compound médio: {overall_sentiment['mean_compound']:+.4f} | "
                f"Pos: {overall_sentiment['pos_pct']:.2f}%, Neu: {overall_sentiment['neu_pct']:.2f}%, "
                f"Neg: {overall_sentiment['neg_pct']:.2f}%)"
            ),
            "* **Sentimento dos Personagens**:",
        ]
    )
    for char in main_character_names:
        cs = character_sentiment[char]
        report_lines.append(
            f"  * **{char}** ({cs['sentence_count']} sentenças): **{cs['label']}** "
            f"(Compound médio: {cs['mean_compound']:+.4f} | Pos: {cs['pos_pct']:.2f}%, "
            f"Neu: {cs['neu_pct']:.2f}%, Neg: {cs['neg_pct']:.2f}%)."
        )

    report_lines.extend(
        [
            (
                f"* **Sentimento do Final da História (últimos 10%)**: **{ending_sentiment['label']}** "
                f"(Compound médio: {ending_sentiment['mean_compound']:+.4f} | "
                f"Pos: {ending_sentiment['pos_pct']:.2f}%, Neu: {ending_sentiment['neu_pct']:.2f}%, "
                f"Neg: {ending_sentiment['neg_pct']:.2f}%)"
            ),
            "",
            "### 4. Distribuição das Palavras e Arco Emocional",
            "",
            "O gráfico de dispersão mostra onde os personagens e temas centrais são mencionados ao longo do livro.",
            "",
            f"![Gráfico de Dispersão para {book_title_pt}]({dispersion_filename})",
            "",
            "O arco de sentimento (20 janelas percentuais) evidencia a trajetória do compound médio VADER do início ao desfecho.",
            "",
            f"![Arco de Sentimento para {book_title_pt}]({arc_filename})",
            "",
            "### 5. Personalidade dos Personagens Principais",
            "",
        ]
    )

    for char in main_character_names:
        report_lines.append(f"* **{char}**: {personality_profiles[char]}")

    report_lines.extend(
        [
            "",
            "---",
            "Este raio-x, gerado por algoritmos, oferece uma visão estruturada e quantitativa da obra, revelando padrões que complementam a leitura humana.",
            "",
        ]
    )

    report_filename = f"analise_{slug}.md"
    if write_files:
        (out_dir / report_filename).write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "fileid": fileid,
        "book_title": book_title_pt,
        "main_characters": list(main_character_names),
        "plot_words": plot_words,
        "dispersion_plot": dispersion_filename,
        "sentiment_arc_plot": arc_filename,
        "report_file": report_filename,
        "top_terms": top_10_terms,
        "overall_sentiment": overall_sentiment,
        "ending_sentiment": ending_sentiment,
        "character_sentiment": character_sentiment,
        "sentiment_arc": sentiment_arc,
        "character_adjectives": {
            char: [{"adjective": adj, "count": int(cnt)} for adj, cnt in adj_list]
            for char, adj_list in char_adjectives.items()
        },
        "personality_profiles": personality_profiles,
        "lexical_dispersion_bins": compute_lexical_dispersion_bins(words, ["Ahab", "whale", "sea", "ship"], num_bins=6)
        if fileid == "melville-moby_dick.txt"
        else compute_lexical_dispersion_bins(words, plot_words[:4], num_bins=6),
        "book_stats": {
            "fileid": fileid,
            "book_title": book_title_pt,
            "total_tokens": total_tokens,
            "alpha_tokens": alpha_count,
            "unique_vocab": unique_vocab,
            "ttr": ttr,
            "sentence_count": sentence_count,
            "mean_sentence_length": mean_sent_len,
            "pos_pct": overall_sentiment["pos_pct"],
            "neu_pct": overall_sentiment["neu_pct"],
            "neg_pct": overall_sentiment["neg_pct"],
            "mean_compound": overall_sentiment["mean_compound"],
            "character_mentions_total": total_char_mentions,
            "character_mention_density_per_1k": char_density,
            "character_counts": char_counts,
        },
    }


def compare_books(
    book_results: Sequence[dict[str, Any]],
    output_dir: str | Path = ".",
    write_files: bool = True,
) -> dict[str, Any]:
    """Consolida e plota o comparativo quantitativo entre os 3 livros."""
    out_dir = Path(output_dir)
    books_summary = [res["book_stats"] for res in book_results]
    payload = {
        "books": books_summary,
        "chart_file": "comparativo_livros.png",
    }

    if write_files:
        reports_dir = out_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "comparativo_livros.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        plot_books_comparison(books_summary, out_dir / "comparativo_livros.png")

    return payload


def plot_books_comparison(books_summary: Sequence[dict[str, Any]], output_path: str | Path) -> Path:
    """Gera painel comparativo entre as três obras analisadas."""
    titles = [b["book_title"] for b in books_summary]
    ttrs = [b["ttr"] * 100.0 for b in books_summary]
    sent_lens = [b["mean_sentence_length"] for b in books_summary]
    pos_vals = [b["pos_pct"] for b in books_summary]
    neu_vals = [b["neu_pct"] for b in books_summary]
    neg_vals = [b["neg_pct"] for b in books_summary]
    densities = [b["character_mention_density_per_1k"] for b in books_summary]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = list(range(len(titles)))

    # Painel 1: Riqueza Lexical (TTR %) e Extensão Média de Sentença
    ax1 = axes[0]
    width = 0.36
    b1 = ax1.bar([i - width / 2 for i in x], ttrs, width, label="TTR (%)", color="#118AB2")
    ax1_r = ax1.twinx()
    b2 = ax1_r.bar([i + width / 2 for i in x], sent_lens, width, label="Tokens/Sentença", color="#FFD166")
    ax1.set_xticks(x)
    ax1.set_xticklabels(titles, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("TTR (%)")
    ax1_r.set_ylabel("Tokens por Sentença")
    ax1.set_ylim(0, max(ttrs) * 1.28)
    ax1_r.set_ylim(0, max(sent_lens) * 1.28)
    ax1.set_title("Complexidade Lexical e Sintática", fontweight="bold")
    ax1.legend([b1, b2], ["TTR (%)", "Tokens/Sentença"], loc="upper left", ncol=2, fontsize=8, frameon=True)

    # Painel 2: Sentimento VADER (%)
    ax2 = axes[1]
    ax2.bar(x, pos_vals, label="Positivo %", color="#06D6A0")
    ax2.bar(x, neu_vals, bottom=pos_vals, label="Neutro %", color="#CBD5E1")
    bottom_neg = [p + n for p, n in zip(pos_vals, neu_vals)]
    ax2.bar(x, neg_vals, bottom=bottom_neg, label="Negativo %", color="#FF6B6B")
    ax2.set_xticks(x)
    ax2.set_xticklabels(titles, rotation=15, ha="right", fontsize=9)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Proporção de Sentenças (%)")
    ax2.set_title("Distribuição de Sentimento (VADER)", fontweight="bold")
    ax2.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True)

    # Painel 3: Densidade de Menções a Personagens (/1.000 palavras)
    ax3 = axes[2]
    bars = ax3.bar(x, densities, color=["#073B4C", "#118AB2", "#06D6A0"])
    ax3.set_xticks(x)
    ax3.set_xticklabels(titles, rotation=15, ha="right", fontsize=9)
    ax3.set_ylim(0, max(densities) * 1.18)
    ax3.set_ylabel("Menções / 1.000 palavras")
    ax3.set_title("Densidade de Personagens Principais", fontweight="bold")
    for bar, val in zip(bars, densities):
        ax3.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Comparativo Quantitativo entre as Obras do Corpus Gutenberg", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def export_moby_dick_summary(moby_result: dict[str, Any], output_dir: str | Path = ".") -> Path:
    """Exporta JSON estruturado consumido pelos painéis HTML e testes de paridade."""
    out_dir = Path(output_dir)
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "fileid": moby_result["fileid"],
        "book_title": moby_result["book_title"],
        "sentiment_method": "VADER (nltk.sentiment.SentimentIntensityAnalyzer)",
        "top_terms": moby_result["top_terms"],
        "overall_sentiment": moby_result["overall_sentiment"],
        "ending_sentiment": moby_result["ending_sentiment"],
        "character_sentiment": moby_result["character_sentiment"],
        "lexical_dispersion_bins": moby_result["lexical_dispersion_bins"],
        "character_adjectives": moby_result["character_adjectives"],
        "sentiment_arc": moby_result["sentiment_arc"],
        "book_stats": moby_result["book_stats"],
    }

    summary_path = reports_dir / "moby_dick_summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def main(output_dir: str | Path = ".") -> dict[str, Any]:
    """Executa a análise completa das três obras e exporta relatórios e JSONs."""
    ensure_nltk_resources()
    sia = SentimentIntensityAnalyzer()
    results: list[dict[str, Any]] = []
    for fileid, chars, title_pt in DEFAULT_BOOKS:
        res = analyze_book(fileid, chars, title_pt, output_dir=output_dir, sia=sia, write_files=True)
        results.append(res)

    moby_summary_path = export_moby_dick_summary(results[0], output_dir=output_dir)
    comparative = compare_books(results, output_dir=output_dir, write_files=True)
    return {
        "books": results,
        "moby_dick_summary_path": str(moby_summary_path),
        "comparative": comparative,
    }
