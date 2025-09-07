import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import re

# Carregar o DataFrame limpo
df = pd.read_csv("/home/ubuntu/cleaned_imdb_data.csv")

# --- Pergunta 1: Qual filme você recomendaria para uma pessoa que você não conhece? ---
recommended_movie = df.sort_values(by=["IMDB_Rating", "No_of_Votes"], ascending=[False, False]).iloc[0]
print("\n--- Recomendação de Filme ---")
print(f"Para uma pessoa que você não conhece, eu recomendaria: {recommended_movie['Series_Title']}")
print(f"IMDB Rating: {recommended_movie['IMDB_Rating']}")
print(f"Número de Votos: {recommended_movie['No_of_Votes']}")
print(f"Gênero: {recommended_movie['Genre']}")
print(f"Overview: {recommended_movie['Overview']}")

# --- Pergunta 2: Quais são os principais fatores que estão relacionados com alta expectativa de faturamento de um filme? ---
print("\n--- Fatores Relacionados a Alto Faturamento ---")
print("Correlação de 'Gross' com outras variáveis numéricas (do EDA):")
print(df[["IMDB_Rating", "Runtime", "Meta_score", "No_of_Votes", "Gross", "Released_Year"]].corr()["Gross"].sort_values(ascending=False))

print("\nTop 5 Gêneros por Faturamento Médio:")
print(df.groupby("Genre")["Gross"].mean().sort_values(ascending=False).head(5))

print("\nTop 5 Diretores por Faturamento Médio:")
print(df.groupby("Director")["Gross"].mean().sort_values(ascending=False).head(5))

print("\nTop 5 Estrelas (Star1) por Faturamento Médio:")
print(df.groupby("Star1")["Gross"].mean().sort_values(ascending=False).head(5))

# --- Pergunta 3: Quais insights podem ser tirados com a coluna Overview? É possível inferir o gênero do filme a partir dessa coluna? ---
print("\n--- Insights da Coluna Overview ---")
action_keywords = ["action", "adventure", "hero", "fight", "war", "battle", "save", "world"]
drama_keywords = ["life", "family", "relationship", "struggle", "emotional", "personal", "journey"]

df["Overview_Lower"] = df["Overview"].str.lower()

def count_keywords(text, keywords):
    count = 0
    for keyword in keywords:
        count += len(re.findall(r"\b" + keyword + r"\b", text))
    return count

df["Action_Keyword_Count"] = df["Overview_Lower"].apply(lambda x: count_keywords(x, action_keywords))
df["Drama_Keyword_Count"] = df["Overview_Lower"].apply(lambda x: count_keywords(x, drama_keywords))

print("\nCorrelação entre contagem de palavras-chave e Gênero (exemplo):")
print(df.groupby("Genre")[["Action_Keyword_Count", "Drama_Keyword_Count"]].mean().head())

print("\nÉ possível inferir o gênero do filme a partir da coluna Overview? ")
print("Sim, é possível inferir o gênero a partir da coluna Overview, mas requer técnicas avançadas de Processamento de Linguagem Natural (NLP).")

# --- Pergunta 4 & 5: Previsão da nota do IMDB ---
print("\n--- Previsão da Nota do IMDB ---")

X = df.drop(columns=["Unnamed: 0", "Series_Title", "IMDB_Rating", "Overview", "Overview_Lower", "Action_Keyword_Count", "Drama_Keyword_Count"])
y = df["IMDB_Rating"]

categorical_features = X.select_dtypes(include=["object"]).columns
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numerical_features),
        ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

print("Tipo de problema: Regressão.")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_rf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(random_state=42))
])

model_rf.fit(X_train, y_train)
y_pred_rf = model_rf.predict(X_test)
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)
print(f"RandomForestRegressor - MSE: {mse_rf:.4f}, R2: {r2_rf:.4f}")

example_movie = {
    'Released_Year': 1994,
    'Certificate': 'A',
    'Runtime': 142,
    'Genre': 'Drama',
    'Meta_score': 80.0,
    'Director': 'Frank Darabont',
    'Star1': 'Tim Robbins',
    'Star2': 'Morgan Freeman',
    'Star3': 'Bob Gunton',
    'Star4': 'William Sadler',
    'No_of_Votes': 2343110,
    'Gross': 28341469.0
}

example_df = pd.DataFrame([example_movie])

predicted_imdb_rating = model_rf.predict(example_df)[0]
print(f"\nNota do IMDB prevista para The Shawshank Redemption: {predicted_imdb_rating:.2f}")

joblib.dump(model_rf, 'imdb_rating_predictor.pkl')
print("Modelo salvo como imdb_rating_predictor.pkl")


