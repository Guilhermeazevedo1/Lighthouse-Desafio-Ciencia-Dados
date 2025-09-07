# Desafio Indicium - Análise de Dados e Previsão de Nota IMDB

Este projeto tem como objetivo realizar uma análise exploratória de dados (EDA) em um dataset de filmes do IMDB, responder a perguntas de negócio específicas e construir um modelo preditivo para a nota do IMDB de um filme.

## Estrutura do Projeto

- `desafio_indicium_imdb.csv`: O dataset original fornecido.
- `pasted_content.txt`: O arquivo com as instruções do desafio.
- `eda.py`: Script Python para a análise exploratória inicial dos dados.
- `eda_part2.py`: Script Python para limpeza de dados e geração de visualizações.
- `analysis_and_model.py`: Script Python que responde às perguntas de negócio, realiza a modelagem preditiva e salva o modelo.
- `cleaned_imdb_data.csv`: Dataset após a etapa de limpeza e pré-processamento.
- `imdb_rating_predictor.pkl`: O modelo de Machine Learning treinado e salvo.
- `numerical_distributions.png`, `gross_distribution.png`, `correlation_matrix.png`, `imdb_rating_vs_runtime_metascore.png`, `gross_vs_votes_imdb_rating.png`, `imdb_rating_by_genre.png`, `gross_by_genre.png`, `top_directors.png`, `top_stars.png`: Gráficos gerados durante a EDA.

## Como Instalar e Executar

### Pré-requisitos

Certifique-se de ter o Python 3.x instalado em sua máquina.

### Instalação das Dependências

Para instalar as bibliotecas Python necessárias, execute o seguinte comando no terminal:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Execução

1. **Análise Exploratória de Dados (EDA):**
   Execute os scripts de EDA para gerar as análises e visualizações iniciais:
   ```bash
   python3 eda.py
   python3 eda_part2.py
   ```
   Os gráficos serão salvos como arquivos `.png` no diretório do projeto.

2. **Análise de Negócio e Modelagem Preditiva:**
   Execute o script principal que responde às perguntas do desafio, treina o modelo e realiza a previsão para o filme de exemplo:
   ```bash
   python3 analysis_and_model.py
   ```
   Este script também salvará o modelo treinado como `imdb_rating_predictor.pkl`.

## Relatórios e Análises

As análises estatísticas e a EDA estão incorporadas nos scripts `eda.py`, `eda_part2.py` e `analysis_and_model.py`. Os resultados textuais são impressos no console durante a execução do `analysis_and_model.py`, e as visualizações são salvas como imagens.

## Boas Práticas de Codificação

Todos os códigos foram desenvolvidos seguindo as boas práticas de codificação, com comentários explicativos e estrutura clara.


