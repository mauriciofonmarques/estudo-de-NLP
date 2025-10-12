Analisador Literário com Processamento de Linguagem Natural

Este repositório documenta um estudo (Em 10 lições) de análise literária computacional, cujo escopo é a aplicação de técnicas de Processamento de Linguagem Natural (PLN) para a extração de perfis analíticos de obras literárias. A metodologia implementada no script visa demonstrar a aplicação prática dos conceitos delineados na obra de referência Natural Language Processing with Python, convertendo textos não estruturados do corpus Gutenberg em dados quantitativos e estruturados. Este processo transforma a interpretação subjetiva da literatura em uma análise objetiva, baseada em dados, revelando padrões de frequência lexical, arcos de sentimento e caracterização de personagens que podem não ser evidentes para um leitor humano.

A abordagem adotada serve como um exemplo prático de como a linguística computacional pode ser empregada para realizar uma crítica literária data-driven. O sistema automatiza a identificação de temas centrais, a análise da evolução da narrativa e o perfil psicológico dos personagens principais, culminando na geração de relatórios analíticos completos para cada obra processada.

Framework Tecnológico
O projeto foi desenvolvido sobre uma base de bibliotecas Python padrão da indústria para análise de dados e PLN. A seleção de ferramentas reflete uma abordagem robusta para cada etapa do pipeline de processamento.

Python 3.x: Linguagem de programação fundamental, selecionada por sua sintaxe clara e pelo ecossistema de bibliotecas maduro para ciência de dados e PLN.

NLTK (Natural Language Toolkit): Utilizado como a principal ferramenta para tarefas de PLN. Suas funcionalidades são empregadas para acessar o corpus Gutenberg, realizar a tokenização de textos, segmentar sentenças, remover stopwords e executar a etiquetagem de classes gramaticais (POS tagging), que serve de base para a identificação de personagens.

Scikit-learn: Empregado para a implementação do modelo de aprendizado de máquina. Especificamente, a biblioteca é utilizada para treinar um classificador de sentimento (Naive Bayes) sobre o corpus de resenhas de filmes, que é subsequentemente usado para avaliar o tom emocional da obra literária.

Matplotlib: Responsável pela geração das visualizações de dados estáticas. A biblioteca é utilizada para criar os gráficos de barras de frequência de termos e os gráficos de dispersão lexical, que ilustram a distribuição de palavras-chave ao longo da narrativa.

Procedimento de Execução
A execução do script foi projetada para ser direta, requerendo a prévia instalação das bibliotecas de dependência, seguida pela invocação do interpretador Python para iniciar o processo de análise.

pip install nltk scikit-learn matplotlib
python analise_literaria.py

O comportamento esperado do script em sua primeira execução inclui o download automático dos corpora e modelos necessários do NLTK, como o corpus Gutenberg, o corpus de resenhas de filmes para o treinamento do modelo de sentimento, e os modelos de tokenização e etiquetagem. Este procedimento de configuração inicial garante que o ambiente de execução possua todos os componentes necessários.


Subsequentemente, o script procederá com a análise sequencial das obras literárias pré-definidas. Para cada obra, um relatório completo em formato Markdown será gerado e salvo no diretório do projeto. Estes relatórios contêm a sumarização do enredo, a análise de termos mais frequentes, a avaliação de sentimento e a caracterização dos personagens. Uma documentação pormenorizada da metodologia e da implementação de cada etapa analítica, incluindo o pré-processamento de dados, a extração de características e a lógica de modelagem, encontra-se disponível no notebook Jupyter (.ipynb) que integra este projeto.

Obs.: No repositório já constam os arquivos resultantes do processo.
