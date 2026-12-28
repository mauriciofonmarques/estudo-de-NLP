"""Wrapper CLI para execução direta da análise literária."""

import matplotlib

matplotlib.use("Agg")

from src.analise_literaria import (  # noqa: E402,F401
    analyze_book,
    compare_books,
    compute_lexical_dispersion_bins,
    compute_sentiment_arc,
    document_features,
    ensure_nltk_resources,
    export_moby_dick_summary,
    extract_character_adjectives,
    generate_personality_analysis_local,
    get_concordance_string,
    get_most_common_words,
    main,
    plot_lexical_dispersion,
    plot_sentiment_arc,
)

if __name__ == "__main__":
    main()
