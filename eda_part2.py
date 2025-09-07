import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("/home/ubuntu/upload/desafio_indicium_imdb.csv")

# Limpeza e conversão de dados

# Coluna 'Gross': Remover vírgulas e converter para numérico
df["Gross"] = df["Gross"].str.replace(",", "").astype(float)

# Coluna 'Runtime': Remover ' min' e converter para numérico
df["Runtime"] = df["Runtime"].str.replace(" min", "").astype(int)

# Coluna 'Released_Year': Converter para numérico. Tratar o valor 'PG' que apareceu na análise inicial.
df = df[df["Released_Year"] != "PG"] # Remover a linha com 'PG'
df["Released_Year"] = df["Released_Year"].astype(int)

# Preencher valores nulos
# Para 'Certificate' e 'Meta_score', preencher com a moda e a média, respectivamente, ou um valor indicativo
df["Certificate"].fillna(df["Certificate"].mode()[0], inplace=True)
df["Meta_score"].fillna(df["Meta_score"].mean(), inplace=True)
df["Gross"].fillna(df["Gross"].median(), inplace=True) # Usar a mediana para Gross devido a possíveis outliers

print("\nInformações do DataFrame após limpeza:")
print(df.info())

# Análise de Distribuição de Variáveis Numéricas

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.histplot(df["IMDB_Rating"], kde=True)
plt.title("Distribuição de IMDB_Rating")

plt.subplot(1, 3, 2)
sns.histplot(df["Runtime"], kde=True)
plt.title("Distribuição de Runtime")

plt.subplot(1, 3, 3)
sns.histplot(df["Meta_score"], kde=True)
plt.title("Distribuição de Meta_score")

plt.tight_layout()
plt.savefig("numerical_distributions.png")
plt.close()

plt.figure(figsize=(10, 5))
sns.histplot(df["Gross"], kde=True)
plt.title("Distribuição de Gross")
plt.savefig("gross_distribution.png")
plt.close()

# Relação entre variáveis numéricas

plt.figure(figsize=(10, 8))
sns.heatmap(df[["IMDB_Rating", "Runtime", "Meta_score", "No_of_Votes", "Gross", "Released_Year"]].corr(), annot=True, cmap="coolwarm")
plt.title("Matriz de Correlação")
plt.savefig("correlation_matrix.png")
plt.close()

# Relação entre IMDB_Rating e outras variáveis

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
sns.scatterplot(x="Runtime", y="IMDB_Rating", data=df)
plt.title("IMDB_Rating vs Runtime")

plt.subplot(1, 2, 2)
sns.scatterplot(x="Meta_score", y="IMDB_Rating", data=df)
plt.title("IMDB_Rating vs Meta_score")

plt.tight_layout()
plt.savefig("imdb_rating_vs_runtime_metascore.png")
plt.close()

# Relação entre Gross e outras variáveis

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
sns.scatterplot(x="No_of_Votes", y="Gross", data=df)
plt.title("Gross vs No_of_Votes")

plt.subplot(1, 2, 2)
sns.scatterplot(x="IMDB_Rating", y="Gross", data=df)
plt.title("Gross vs IMDB_Rating")

plt.tight_layout()
plt.savefig("gross_vs_votes_imdb_rating.png")
plt.close()

# Análise de Gênero

plt.figure(figsize=(12, 6))
sns.boxplot(x="Genre", y="IMDB_Rating", data=df.head(50))
plt.xticks(rotation=90)
plt.title("IMDB_Rating por Gênero (Top 50)")
plt.tight_layout()
plt.savefig("imdb_rating_by_genre.png")
plt.close()

plt.figure(figsize=(12, 6))
sns.boxplot(x="Genre", y="Gross", data=df.head(50))
plt.xticks(rotation=90)
plt.title("Gross por Gênero (Top 50)")
plt.tight_layout()
plt.savefig("gross_by_genre.png")
plt.close()

# Análise de Diretor e Estrelas

plt.figure(figsize=(12, 6))
df["Director"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Diretores por Número de Filmes")
plt.savefig("top_directors.png")
plt.close()

plt.figure(figsize=(12, 6))
df["Star1"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Estrelas (Star1) por Número de Filmes")
plt.savefig("top_stars.png")
plt.close()

# Salvar o DataFrame limpo para uso futuro
df.to_csv("/home/ubuntu/cleaned_imdb_data.csv", index=False)


