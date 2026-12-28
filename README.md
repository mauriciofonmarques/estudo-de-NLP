# Estudo de PLN e Analisador Literário Computacional

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NLTK](https://img.shields.io/badge/NLTK-3.9%2B-green)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5%2B-orange)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8%2B-informational)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Repositório de estudo prático de **Processamento de Linguagem Natural (PLN)** em Python, composto por **10 lições didáticas** baseadas em *Natural Language Processing with Python* (NLTK) e por um **pipeline modular de análise literária** aplicado a três obras do corpus Gutenberg (*Moby Dick*, *Razão e Sensibilidade* e *Alice no País das Maravilhas*).

- **Infográfico interativo (ao vivo):** [mauriciofonmarques.github.io/estudo-de-NLP](https://mauriciofonmarques.github.io/estudo-de-NLP/)
- **Notebook principal:** [`analise_literaria.ipynb`](analise_literaria.ipynb)
- **Pipeline modular:** [`src/analise_literaria.py`](src/analise_literaria.py) e [`analise_literaria.py`](analise_literaria.py)
- **Código do resumo visual:** [`docs/index.html`](docs/index.html) e [`resumo.html`](resumo.html)

---

## Visão Geral do Projeto

### 1. As 10 Lições Didáticas (`analise_literaria.ipynb`)
1. **Sentimento em Críticas de Cinema (`movie_reviews`)**: `FreqDist.most_common(2000)`, matching case-insensitive e nota sobre *domain shift* ao aplicar modelos de cinema em literatura do século XIX.
2. **Filtro de Spam (`SMSSpamCollection`)**: Download automatizado, extração de features e classificação *spam vs ham* (98,80% de acurácia).
3. **Identificação de Idioma (`udhr`)**: Classificação por sobreposição de vocabulário mais frequente em 5 idiomas.
4. **Classificação de Gênero de Nomes (`names`)**: Extração de características morfológicas (`last_letter`).
5. **Etiquetador Gramatical — POS Tagging (`brown`)**: `DefaultTagger` + `UnigramTagger` + `BigramTagger` com *backoff* (`accuracy`: 84,52%).
6. **Chunking de Sintagmas Nominais (`conll2000`)**: Expressões regulares com `RegexpParser` e avaliação via `.accuracy()`.
7. **Reconhecimento de Entidades Nomeadas — NER**: `nltk.ne_chunk` para pessoas, organizações e locais.
8. **Perguntas e Respostas com Gramática Livre de Contexto (CFG)**: `ChartParser` sobre árvore sintática simples.
9. **Geração de Texto com Bigramas (`genesis`)**: `ConditionalFreqDist` com semente fixa (`random.seed(42)`).
10. **Classificação de Tópicos de Notícias (`reuters`)**: `SklearnClassifier(MultinomialNB())` com split oficial `training/` vs `test/` por `fileid` único (sem *data leakage*) e vocabulário ajustado apenas no treino (79,79% de acurácia).

### 2. Pipeline Modular de Análise Literária (`src/analise_literaria.py` + `analise_literaria.py`)
- **Frequência e Concordâncias**: Top 10 termos de conteúdo (filtragem alfabética sem *stopwords*) e contextos via `nltk.Text.concordance`.
- **Análise de Sentimento (VADER)**: `SentimentIntensityAnalyzer` por sentença (`Positivo >= 0.05`, `-0.05 < Neutro < 0.05`, `Negativo <= -0.05`), cobrindo obra completa, últimos 10% e menções por personagem.
- **Dispersão Lexical Direta (Matplotlib)**: Plotagem sobre offsets de tokens em minúsculas com eixo Y ordenado do topo para baixo, preservando rótulos à esquerda (`bbox_inches='tight'`) e garantindo 5 personagens + 5 termos temáticos não-personagem.
- **Arco Emocional (P3-A)**: Evolução do *compound* médio VADER em 20 janelas percentuais (`arco_sentimento_*.png`).
- **Comparativo entre 3 Obras (P3-B)**: Vocabulário único, TTR (*Type-Token Ratio*), tamanho médio de sentença, sentimento VADER e densidade de menções a personagens (`comparativo_livros.png`, `reports/comparativo_livros.json`).
- **Personalidade por Adjetivos**: Janela `±5` tokens sobre sentenças etiquetadas (`nltk.pos_tag_sents`), filtrando estritamente `t.startswith('JJ') and w.isalpha() and len(w) > 1`.

---

## Pré-requisitos e Corpora NLTK

Instale as dependências em um ambiente virtual isolado:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Na primeira execução, `ensure_nltk_resources()` verifica e baixa automaticamente os recursos faltantes tratando `LookupError` (incluindo `gutenberg`, `stopwords`, `vader_lexicon`, `punkt`, `punkt_tab`, `averaged_perceptron_tagger`, `averaged_perceptron_tagger_eng` e, para as lições do notebook, `movie_reviews`, `brown`, `conll2000`, `udhr`, `names`, `genesis`, `reuters`, `maxent_ne_chunker`, `maxent_ne_chunker_tab` e `words`).

---

## Como Executar

### Via CLI
```bash
python analise_literaria.py
```
Gera os relatórios `analise_*.md`, os gráficos `dispersao_*.png`, `arco_sentimento_*.png`, `comparativo_livros.png` e os JSONs estruturados em `reports/`.

### Via Notebook Jupyter
```bash
jupyter nbconvert --to notebook --execute --inplace analise_literaria.ipynb
```

### Painel Interativo HTML
Abra `resumo.html` localmente ou acesse a versão publicada em `docs/index.html` (GitHub Pages).

---

## Resultados Reais Obtidos

### Comparativo Quantitativo (Corpus Gutenberg)

| Obra | Tokens | Vocabulário Único | TTR | Tokens/Sentença | Positivo % | Neutro % | Negativo % | Compound Médio | Densidade Personagens (/1k) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Moby Dick** | 260.819 | 16.948 | 7,76% | 25,93 | 31,12% | 42,32% | 26,56% | +0,0269 | 5,67 |
| **Razão e Sensibilidade** | 141.576 | 6.283 | 5,20% | 28,32 | 49,09% | 25,73% | 25,19% | +0,1684 | 15,52 |
| **Alice no País das Maravilhas** | 34.110 | 2.569 | 9,40% | 20,03 | 30,24% | 44,74% | 25,01% | +0,0290 | 22,68 |

### Destaques de *Moby Dick* (`reports/moby_dick_summary.json`)
- **Top 5 termos de conteúdo**: `whale` (1.226), `one` (921), `like` (647), `upon` (566), `man` (527).
- **Sentimento VADER (geral vs. final 10%)**: Geral `Neutro` (`compound +0,0269`; 31,12% Pos / 42,32% Neu / 26,56% Neg) e Final 10% `Neutro` (`compound -0,0116`; 24,95% Pos / 48,11% Neu / 26,94% Neg).
- **Personagens em *Moby Dick***: `Ahab` (476 sentenças, `compound -0,0423`, Neg 38,87%), `Ishmael` (19 sentenças nominais, `compound +0,0570`, Neu 52,63%), `Starbuck` (188 sentenças, `compound -0,0492`, Neg 40,43%), `Queequeg` (236 sentenças, `compound +0,0528`), `Stubb` (236 sentenças, `compound +0,0573`).
- **Adjetivos associados a Ahab**: `old` (19), `wild` (5), `cried` (5), `full` (4), `such` (4).
- **Adjetivos associados a Ishmael**: `dear` (1), `sure` (1), `last` (1), `same` (1), `magnanimous` (1).

### Visualizações Geradas

![Comparativo Quantitativo entre as Obras](comparativo_livros.png)

| Dispersão Lexical | Arco de Sentimento (VADER) |
| :---: | :---: |
| ![Dispersão Moby Dick](dispersao_melville-moby_dick_txt.png) | ![Arco Moby Dick](arco_sentimento_melville-moby_dick_txt.png) |
| ![Dispersão Razão e Sensibilidade](dispersao_austen-sense_txt.png) | ![Arco Razão e Sensibilidade](arco_sentimento_austen-sense_txt.png) |
| ![Dispersão Alice](dispersao_carroll-alice_txt.png) | ![Arco Alice](arco_sentimento_carroll-alice_txt.png) |

---

## Limitações e Próximos Passos

- **Limitações**:
  - O léxico VADER foi calibrado em inglês contemporâneo/mídias sociais e pode subestimar ironia vitoriana ou vocabulário náutico arcaico do século XIX.
  - O `averaged_perceptron_tagger_eng` ocasionalmente etiqueta verbos em diálogos invertidos (ex.: `"cried Ahab"`) como `JJ`, exigindo filtragem semântica adicional em análises linguísticas mais finas.
  - Narradores em 1ª pessoa como *Ishmael* aparecem poucas vezes pelo próprio nome no texto (19 sentenças), sub-representando sua voz quando filtrada apenas por nome próprio.
- **Próximos Passos**:
  - Substituir janelas fixas de `±5` tokens por dependências sintáticas (`amod`, `nsubj`) com spaCy para vincular adjetivos diretamente ao personagem-alvo.
  - Aplicar modelos *transformer* pré-treinados (*fine-tuned* em literatura/ficção) para comparação com o baseline léxico VADER.
  - Segmentar o arco de sentimento explicitamente por capítulos além das janelas percentuais.

---

## Licença

Distribuído sob a licença MIT. Consulte [`LICENSE`](LICENSE) para mais informações.
